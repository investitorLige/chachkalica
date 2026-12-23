import json
import os
import tempfile
from pathlib import Path
from unittest import mock

from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TestCase, override_settings

from datamachine import guard, mount, queues, server, ssh, switch, transfer
from datamachine import state as front_state
from datamachine.ssh import DataMachineError

SERVER = {"postgres": {"host": "10.0.0.5", "port": 5432, "db": "fleet", "user": "fleet", "password": "pw"},
          "redis": {"host": "10.0.0.5", "port": 6379, "password": "rp"},
          "home": {"front_id": "main", "environment": {"TRAINING_SERVICE_URL": "http://10.0.0.2:8201"}}}
KEY = "chachkalica-data-machine ssh-ed25519 AAAAkey"


class FrontMixin:
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.front = Path(tmp.name)
        for p in (mock.patch.object(front_state, "front_dir", lambda: self.front),
                  mock.patch.object(ssh, "public_key", lambda: "ssh-ed25519 AAAA front")):
            p.start()
            self.addCleanup(p.stop)
        guard._cache.clear()
        self.addCleanup(guard._cache.clear)


class StateTests(FrontMixin, SimpleTestCase):
    def test_file_is_private_and_round_trips(self):
        front_state.update(host="10.0.0.5", server=SERVER)
        self.assertEqual(front_state.load()["server"], SERVER)
        self.assertEqual(front_state.path().stat().st_mode & 0o777, 0o600)

    def test_broken_file_reads_as_not_attached(self):
        front_state.path().write_text("{nope")
        self.assertFalse(front_state.load()["attached"])

    def test_environment_for_other_front_uses_home_services(self):
        with mock.patch.dict(os.environ, {"TRAINING_SERVICE_URL": "own"}):
            front_state.apply_to_environment({"server": SERVER, "front_id": "lab"})
            self.assertEqual(os.environ["POSTGRES_HOST"], "10.0.0.5")
            self.assertEqual(os.environ["REDIS_URL"], "redis://:rp@10.0.0.5:6379/0")
            self.assertEqual(os.environ["TRAINING_SERVICE_URL"], "http://10.0.0.2:8201")

    def test_home_front_keeps_its_own_services(self):
        with mock.patch.dict(os.environ, {"TRAINING_SERVICE_URL": "own"}):
            front_state.apply_to_environment({"server": SERVER, "front_id": "main"})
            self.assertEqual(os.environ["TRAINING_SERVICE_URL"], "own")


class ConfigTests(SimpleTestCase):
    GOOD = {"host": "10.0.0.5", "port": "22", "username": "chk", "root_path": "/data/chachkalica/"}

    def test_cleans(self):
        self.assertEqual(ssh.clean_config(self.GOOD),
                         {"host": "10.0.0.5", "port": 22, "username": "chk", "root_path": "/data/chachkalica"})

    def test_always_uses_a_folder_of_its_own(self):
        for given in ("/mnt/data", "/mnt/data/", "/mnt/data/chachkalica", "/mnt/data/chachkalica/"):
            self.assertEqual(ssh.clean_config({**self.GOOD, "root_path": given})["root_path"],
                             "/mnt/data/chachkalica")

    def test_setup_refuses_a_folder_with_other_files(self):
        state = {**front_state.DEFAULTS, "host": "127.0.0.1", "report": {"docker": "yes"}}
        with mock.patch.object(server, "read_marker", return_value={}), \
                mock.patch.object(server.ssh, "remote", return_value="incoming\n01_DATA\n") as remote:
            with self.assertRaisesMessage(DataMachineError, "01_DATA"):
                server.prepare(state)
            remote.assert_called_once()

    def test_passwords_stay_out_of_the_data_folder(self):
        state = {**front_state.DEFAULTS, "root_path": "/mnt/data/chachkalica"}
        with mock.patch.object(server.ssh, "remote") as remote:
            server.write_remote(state, f"{server.PRIVATE}/connection.json", "{}")
            self.assertNotIn("/mnt/data", remote.call_args.args[1])

    def test_refuses_what_a_shell_or_ssh_would_interpret(self):
        for bad in ({"host": "-oProxyCommand=x"}, {"host": "a b"}, {"username": "-l"}, {"port": "0"},
                    {"root_path": "/"}, {"root_path": "/data/../etc"}, {"root_path": "/a;rm"},
                    {"root_path": "data"}):
            with self.subTest(bad), self.assertRaises(DataMachineError):
                ssh.clean_config({**self.GOOD, **bad})


class MountTests(FrontMixin, SimpleTestCase):
    def _mounted(self, *lines):
        with mock.patch.object(mount.Path, "read_text", return_value="\n".join(lines)):
            return mount.mounted_source(Path("/app/data"))

    def test_reads_only_our_mount_and_the_top_one(self):
        local = "1 2 8:1 /x /app/data rw - ext4 /dev/sda1 rw"
        remote = "2 1 0:50 / /app/data rw - fuse.rclone chk@h:/data rw"
        self.assertIsNone(self._mounted(local))
        self.assertEqual(self._mounted(local, remote), "chk@h:/data")

    @override_settings(FLEET_HOST_DATA_DIR="/srv/app/data", FRONT_HOST_DIR="/srv/front")
    def test_helper_keeps_the_cache_rules_and_pins_the_host_key(self):
        state = {**front_state.DEFAULTS, "host": "h", "port": 2222, "username": "chk",
                 "root_path": "/data/chk", "host_key": KEY}
        cmd = mount.helper_command(state)
        self.assertIn("KNOWN_HOSTS=[h]:2222 ssh-ed25519 AAAAkey", cmd)
        self.assertIn("--vfs-cache-max-age 168h", cmd[-1])
        self.assertIn("--sftp-host-key-algorithms ssh-ed25519", cmd[-1])
        self.assertIn("--vfs-cache-min-free-space", cmd[-1])
        self.assertIn("type=bind,source=/srv/app,target=/host,bind-propagation=rshared", cmd)


class TransferTests(FrontMixin, SimpleTestCase):
    def test_progress_line(self):
        p = transfer.parse_progress("  1,234,567  12%  110.00MB/s    0:01:02 (xfr#5, to-chk=10/100)")
        self.assertEqual((p["bytes"], p["percent"], p["files_left"], p["files"]), (1234567, 12, 10, 100))

    def test_server_folders_are_never_deleted(self):
        state = {**front_state.DEFAULTS, "host": "h", "host_key": KEY}
        cmd = transfer.command(state, Path("/k"), "/app/data", "", delete=True)
        for name in ("incoming", "backups", "models", server.MARKER):
            self.assertIn(f"--exclude=/{name}", cmd)


class QueueTests(FrontMixin, SimpleTestCase):
    def test_names(self):
        with override_settings(FRONT_ID="lab"):
            self.assertEqual(queues.name_for("default"), "default@lab")
            self.assertEqual(queues.name_for("default@lab"), "default@lab")
            self.assertEqual(queues.name_for("gpu"), "gpu")
        with override_settings(FRONT_ID="main"):
            self.assertEqual(queues.name_for("default"), "default")

    def test_containers_start_on_the_home_front(self):
        self.assertIsNone(queues.home_front())
        front_state.update(attached=True, front_id="lab", server=SERVER)
        self.assertEqual(queues.home_front(), "main")
        with override_settings(FRONT_ID="lab"):
            import django_rq

            self.assertEqual(django_rq.get_queue("default").name, "default@lab")
            home = queues.home_queue()
            self.assertEqual((home.name, home.key), ("default", "rq:queue:default"))


class SwitchTests(FrontMixin, TestCase):
    def _state(self, **kw):
        return {**front_state.DEFAULTS, "host": "h", "status": "ok", **kw}

    def _blockers(self, mode, marker, **kw):
        with mock.patch.object(switch, "busy", return_value=[]):
            return switch.blockers(self._state(report={"status": marker, "rsync": "yes"}, **kw), mode)

    def test_settings_know_this_fronts_queue_names(self):
        from django.conf import settings

        for name in queues.PER_FRONT:
            self.assertIn(queues.name_for(name), settings.RQ_QUEUES)

    def test_detach_waits_for_work_on_this_front(self):
        with mock.patch.object(switch, "busy", return_value=["1 background job(s) running"]) as busy:
            self.assertEqual(len(switch.blockers(self._state(attached=True), "detach")), 1)
            busy.assert_called_once_with(attached=True)

    @override_settings(FLEET_HOST_DATA_DIR="/srv/app/data")
    def test_label_studios_of_other_stacks_are_left_alone(self):
        def ls(name, source):
            return {"Name": name, "Mounts": [{"Destination": "/label-studio/data/local/source", "Source": source}]}

        found = json.dumps([ls("/a", "/srv/app/data/source"), ls("/b", "/srv/other/data/source"),
                            ls("/c", "/srv/app/data2/source")])
        with mock.patch.object(switch.dk, "docker", side_effect=["1 2 3", found]):
            self.assertEqual([c["Name"] for c in switch.dk.label_studios()], ["/a"])

    def test_migrate_only_into_an_empty_machine(self):
        self.assertEqual(self._blockers("migrate", "empty"), [])
        self.assertIn("already holds data", self._blockers("migrate", "ready")[0])

    def test_attach_only_to_a_filled_machine(self):
        self.assertEqual(self._blockers("attach", "ready"), [])
        self.assertIn("still empty", self._blockers("attach", "empty")[0])
        self.assertIn("already attached", self._blockers("attach", "ready", attached=True)[0])

    def test_set_aside_and_back(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(switch, "HOST_APP", Path(tmp)):
            (Path(tmp) / "data").mkdir()
            (Path(tmp) / "data" / "f").write_text("mine")
            switch._set_data_aside(mock.Mock())
            self.assertEqual(list((Path(tmp) / "data").iterdir()), [])
            switch._put_data_back()
            self.assertEqual((Path(tmp) / "data" / "f").read_text(), "mine")

    def test_watch_restarts_only_containers_on_another_mount(self):
        from datamachine import watch

        def container(name, pid):
            return {"Name": f"/{name}", "State": {"Pid": pid},
                    "Mounts": [{"Destination": "/app/data", "Source": "/srv/app/data"}]}

        entries = {"self": ("0:60", "x"), "1": ("0:60", "x"), "2": ("0:51", "x"), "3": None}
        with mock.patch.object(watch.dk, "siblings", return_value=[container("fine", 1), container("old", 2),
                                                                   container("none", 3)]), \
                mock.patch.object(watch.dk, "label_studios", return_value=[]), \
                mock.patch.object(watch.mount, "mount_entry", side_effect=lambda t, pid="self": entries[str(pid)]), \
                mock.patch.object(watch.mount, "is_current", return_value=True):
            self.assertEqual(watch.stale(front_state.DEFAULTS), ["old", "none"])

    def test_failure_before_the_end_goes_back_to_local_data(self):
        front_state.save(self._state(report={"status": "empty", "rsync": "yes"}))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(switch, "HOST_APP", Path(tmp)), \
                mock.patch.multiple(switch, blockers=mock.Mock(return_value=[]), _stop_app=mock.Mock(return_value=["w"]),
                                    _restart_app=mock.DEFAULT, _move_database=mock.DEFAULT,
                                    _home=mock.Mock(return_value={})) as m, \
                mock.patch.multiple(switch.server, read_connection=mock.Mock(return_value=SERVER),
                                    check_reachable=mock.DEFAULT, write_home=mock.DEFAULT,
                                    check_front_name=mock.DEFAULT, register_front=mock.DEFAULT), \
                mock.patch.multiple(switch.transfer, copy=mock.DEFAULT, differences=mock.Mock(return_value=[])), \
                mock.patch.object(switch.ssh, "test", side_effect=lambda s: s), \
                mock.patch.object(switch.mount, "unmount"), \
                mock.patch.object(switch.mount, "mount", side_effect=DataMachineError("no mount")):
            (Path(tmp) / "data").mkdir()
            (Path(tmp) / "data" / "f").write_text("mine")
            with self.assertRaises(DataMachineError):
                switch.run("migrate", "main")
            self.assertTrue((Path(tmp) / "data" / "f").exists())
            m["_restart_app"].assert_called_once()
        self.assertFalse(front_state.load()["attached"])
        self.assertEqual(switch.status()["error"], "no mount")


class GuardTests(FrontMixin, TestCase):
    def test_pages_close_while_switching_but_settings_stay(self):
        front_state.write_json(switch.status_file(), {"state": "running"})
        self.assertEqual(self.client.get("/api/me").status_code, 503)
        self.assertEqual(self.client.get("/app/setup").status_code, 200)
        self.assertNotEqual(self.client.get("/api/data-machine/brief").status_code, 503)

    def test_attached_without_mount_is_closed(self):
        front_state.update(attached=True, host="h", server=SERVER)
        with override_settings(DATA_MACHINE_ATTACHED=True):
            self.assertEqual(self.client.get("/api/me").json()["data_machine"], "unmounted")


class ApiTests(FrontMixin, TestCase):
    def setUp(self):
        super().setUp()
        for p in (mock.patch.object(ssh, "test", side_effect=lambda s: s),):
            p.start()
            self.addCleanup(p.stop)

    def test_fresh_front_needs_the_setup_code(self):
        from datamachine.management.commands.data_machine import setup_code

        self.assertEqual(self.client.get("/api/data-machine").json()["access"], "code")
        self.assertEqual(self.client.get("/api/data-machine", HTTP_X_SETUP_CODE="wrong").status_code, 403)
        self.assertEqual(self.client.get("/api/data-machine", HTTP_X_SETUP_CODE=setup_code()).status_code, 200)

    def test_only_administrators(self):
        User = get_user_model()
        User.objects.create_superuser("root", password="x")
        self.assertEqual(self.client.get("/api/data-machine").json()["access"], "login")
        self.client.force_login(User.objects.create_user("staff", is_staff=True))
        self.assertEqual(self.client.get("/api/data-machine").json()["access"], "forbidden")

    def test_save_never_answers_with_passwords(self):
        self.client.force_login(get_user_model().objects.create_superuser("root", password="x"))
        front_state.update(server=SERVER)
        res = self.client.post("/api/data-machine/save", json.dumps(ConfigTests.GOOD), "application/json")
        self.assertEqual(res.json()["config"]["host"], "10.0.0.5")
        self.assertNotIn('"pw"', res.content.decode())

    def test_attached_front_cannot_be_repointed(self):
        self.client.force_login(get_user_model().objects.create_superuser("root", password="x"))
        front_state.update(host="other", attached=True, server=SERVER)
        res = self.client.post("/api/data-machine/save", json.dumps(ConfigTests.GOOD), "application/json")
        self.assertIn("Detach", res.json()["error"])
