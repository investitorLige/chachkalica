"""Make, list or revoke bearer tokens for the Synthetic MCP endpoint (/mcp/synth).

    manage.py synth_mcp_token alice --name "alice laptop"   # prints the token once
    manage.py synth_mcp_token --list
    manage.py synth_mcp_token --revoke <id>

A user that doesn't exist is created as staff (not superuser), with no usable
password: the token is how it signs in.
"""

from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand, CommandError

from synthgen.mcp import new_token
from synthgen.models import McpToken


class Command(BaseCommand):
    help = "Make, list or revoke tokens for the Synthetic MCP endpoint."

    def add_arguments(self, parser):
        parser.add_argument("username", nargs="?")
        parser.add_argument("--name", default="", help="Who or what holds the token.")
        parser.add_argument("--list", action="store_true")
        parser.add_argument("--revoke", type=int, metavar="ID")

    def handle(self, *args, username=None, name="", list=False, revoke=None, **opts):
        if list:
            for t in McpToken.objects.select_related("user"):
                state = "revoked" if t.revoked else f"last used {t.last_used_at or 'never'}"
                self.stdout.write(f"{t.pk:>4}  {t.prefix}…  {t.user.username:<16} {t.name:<24} {state}")
            return
        if revoke:
            if not McpToken.objects.filter(pk=revoke).update(revoked=True):
                raise CommandError(f"No token {revoke}.")
            self.stdout.write(f"Revoked token {revoke}.")
            return
        if not username:
            raise CommandError("Give a username, --list or --revoke ID.")
        User = get_user_model()
        user = User.objects.filter(username=username).first()
        if user is None:
            user = User.objects.create_user(username, is_staff=True)
            user.set_unusable_password()
            user.save()
            self.stdout.write(f"Created staff user {username!r}.")
        elif not (user.is_active and user.is_staff):
            raise CommandError(f"{username!r} must be an active staff user.")
        row, token = new_token(user, name or username)
        self.stdout.write(f"Token {row.pk} for {username} (shown once, store it now):\n{token}")
