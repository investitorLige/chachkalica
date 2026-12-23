"""A node that drops a video eval mid-run: ride out blips, restart after a reset."""

from pathlib import Path
from unittest import mock

import requests
from django.test import SimpleTestCase

from videos.services import video_eval as ve


def _run():
    run = mock.MagicMock()
    run.pk = 17
    run.node.name = "node_a"
    run.results = {}
    run.CANCEL_REQUESTED = "cancel_requested"
    run.status = "running"
    return run


class PollStatusTests(SimpleTestCase):
    def test_blip_inside_grace_is_ridden_out(self):
        run, state = _run(), {}
        with mock.patch("training.services.runner.fetch_video_eval_status",
                        side_effect=requests.ConnectionError("down")):
            self.assertIsNone(ve._poll_status(run, run.node, state))
        self.assertIn("silent_since", state)

    def test_answer_clears_silence(self):
        run, state = _run(), {"silent_since": 1.0}
        with mock.patch("training.services.runner.fetch_video_eval_status",
                        return_value={"status": "running"}):
            self.assertEqual(ve._poll_status(run, run.node, state)["status"], "running")
        self.assertNotIn("silent_since", state)

    def test_silence_past_grace_is_lost(self):
        run = _run()
        state = {"silent_since": -ve.NODE_UNREACHABLE_GRACE - 1e9}
        with mock.patch("training.services.runner.fetch_video_eval_status",
                        side_effect=requests.Timeout("slow")):
            with self.assertRaises(ve.NodeLost):
                ve._poll_status(run, run.node, state)

    def test_no_record_means_node_restarted(self):
        run = _run()
        with mock.patch("training.services.runner.fetch_video_eval_status",
                        return_value={"status": "unknown"}):
            with self.assertRaises(ve.NodeLost):
                ve._poll_status(run, run.node, {})

    def test_client_error_is_not_an_outage(self):
        run = _run()
        resp = mock.Mock(status_code=401)
        with mock.patch("training.services.runner.fetch_video_eval_status",
                        side_effect=requests.HTTPError(response=resp)):
            with self.assertRaises(requests.HTTPError):
                ve._poll_status(run, run.node, {})


@mock.patch.object(ve, "evals_dir", return_value=Path("/nonexistent"))
class RestartTests(SimpleTestCase):
    def test_restarts_after_lost_node_then_succeeds(self, _):
        run = _run()
        attempts = mock.Mock(side_effect=[ve.NodeLost("gone"), False])
        with mock.patch.object(ve, "_node_attempt", attempts), \
                mock.patch.object(ve, "_wait_for_node", return_value=True) as wait:
            result = ve._run_on_node(run, [], {}, 3, Path("/nonexistent"))
        self.assertEqual(attempts.call_count, 2)
        wait.assert_called_once()
        self.assertFalse(result["cancelled"])
        self.assertEqual(run.last_error, "")

    def test_gives_up_after_max_restarts(self, _):
        run = _run()
        lost = mock.Mock(side_effect=ve.NodeLost("gone"))
        with mock.patch.object(ve, "_node_attempt", lost), \
                mock.patch.object(ve, "_wait_for_node", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "gave up"):
                ve._run_on_node(run, [], {}, 3, Path("/nonexistent"))
        self.assertEqual(lost.call_count, ve.NODE_LOST_RETRIES + 1)

    def test_stop_while_waiting_counts_as_cancel(self, _):
        run = _run()
        with mock.patch.object(ve, "_node_attempt", side_effect=ve.NodeLost("gone")), \
                mock.patch.object(ve, "_wait_for_node", return_value=False):
            result = ve._run_on_node(run, [], {}, 3, Path("/nonexistent"))
        self.assertTrue(result["cancelled"])
