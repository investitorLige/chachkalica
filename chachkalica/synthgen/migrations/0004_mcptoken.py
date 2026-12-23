from django.conf import settings
from django.db import migrations, models
import django.db.models.deletion


class Migration(migrations.Migration):

    dependencies = [
        ('synthgen', '0003_synthrun_hidden'),
        migrations.swappable_dependency(settings.AUTH_USER_MODEL),
    ]

    operations = [
        migrations.CreateModel(
            name='McpToken',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('name', models.CharField(help_text="Who or what holds it, e.g. 'alice laptop'.", max_length=128)),
                ('digest', models.CharField(max_length=64, unique=True)),
                ('prefix', models.CharField(help_text="The token's first characters, to tell tokens apart.", max_length=12)),
                ('created_at', models.DateTimeField(auto_now_add=True)),
                ('last_used_at', models.DateTimeField(blank=True, null=True)),
                ('revoked', models.BooleanField(default=False)),
                ('user', models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name='synth_mcp_tokens', to=settings.AUTH_USER_MODEL)),
            ],
            options={'verbose_name': 'synthetic MCP token', 'ordering': ['-created_at']},
        ),
    ]
