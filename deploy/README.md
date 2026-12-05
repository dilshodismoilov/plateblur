# Deployment (CI/CD)

The bot runs on our VPS (`uz_vps`) as the systemd service `plateblur-bot`.

## How it works

`.github/workflows/ci-cd.yml` does two things:

1. **On every pull request and every push to `main`:** it installs `bot/requirements.txt` and runs `pytest bot/tests`.
2. **On a push to `main` where the tests pass:** it connects to the VPS over SSH and runs `deploy/deploy.sh <commit>`. The script:
   - moves `~/plateblur` to that commit;
   - reinstalls dependencies, but only when `bot/requirements.txt` changed;
   - restarts the service;
   - checks that the bot is still running after 15 seconds. If it isn't, the job fails and the job log shows the bot's last log lines.

The SSH key that GitHub uses can **only** run `deploy.sh`. It has no shell and no port forwarding (`restrict,command=...` in `~/.ssh/authorized_keys`).

## Server setup (already done once)

- `~/plateblur` was cloned with a read-only deploy key (`~/.ssh/plateblur_deploy`).
- `~/plateblur/.venv` uses Python 3.12 and was created with `uv`.
- `deploy/plateblur-bot.service` was copied to `/etc/systemd/system/` and enabled.
- These GitHub secrets are set: `VPS_SSH_KEY`, `VPS_KNOWN_HOSTS`, `VPS_HOST`, `VPS_USER`, `VPS_PORT`.

The bot token is not in git. It lives only in `~/plateblur/.env` on the server, as `TELEGRAM_BOT_TOKEN=...`.

## The server's CPU is old

The VPS's virtual CPU lacks SSE4.1 and x86-64-v2, which affects the code in two ways:
- `bot/requirements.txt` pins `numpy<2.4`.
- `training/predict.py` turns off oneDNN, torch's fast CPU backend, when oneDNN can't run.

One photo takes about 0.3 s on the server.

## Useful commands (on the server)

```bash
systemctl status plateblur-bot          # is it running?
journalctl -u plateblur-bot -f          # live logs
sudo systemctl restart plateblur-bot    # restart by hand
```

## Testing the bot on your own laptop

Telegram lets **only one program** receive a bot's messages at a time. If you run `python bot/main.py` with the same token as the server, both get `Conflict` errors. For local testing, create a second bot with @BotFather and put **its** token in your local `.env`.
