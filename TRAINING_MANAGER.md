# Training Manager

A simple session management system for training with auto-resume capability.

## OPUS-100 from-scratch model: resume and Telegram

The current trainer uses `checkpoints_xl/latest.pt` and resumes
from the next completed epoch. The `resume_translation_training.ps1` launcher
checks for an existing run and logs output to `logs/training_xl.log`. Telegram
updates cover run/epoch starts, 20% progress milestones, validation, best
checkpoints, completion, and failures. Notifications use `TELEGRAM_BOT_TOKEN`
and `CHAT_ID` from `.env`; delivery failures do not interrupt training.

A per-user Windows Task Scheduler installer is provided at
`install_translation_training_autoresume.ps1` to launch/resume training when the
user signs in. **The task has not been registered:** Windows Defender blocked
access to the installer as potentially unwanted software. Do not bypass that
protection; review/clear the file with Defender first, then run the installer
from PowerShell. Once enabled, remove the task with:

```powershell
Unregister-ScheduledTask -TaskName TransformerTranslationAutoResume -Confirm:$false
```

## Training scripts

`train_xl.py` trains the English-to-French Transformer from random
initialization (`config_xl.py`: full ~1M OPUS-100 pairs, 32K vocab,
~77M params). It uses OPUS-100 data and the separate tokenizers in
`tokenizers_xl/`; it does not load pretrained translation weights. The latest
checkpoint is saved at epoch boundaries in `checkpoints_xl/latest.pt`, and
the lowest validation-loss checkpoint is kept as `best.pt` in the same
directory.

Run or resume training in the foreground with:

```powershell
.\venv\Scripts\python.exe train_xl.py
```

Use `resume_translation_training.ps1` for logged launch with duplicate-process
protection. The scheduled task, when Defender permits the installer and the user
registers it, calls this launcher at sign-in. Training continues only while the
machine is on; sign-in after a restart resumes from the latest completed epoch.

For translation, use `translate_big.py` / `translate_xl.py`;
`translate_improved.py` targets the older v3 checkpoint:

```powershell
.\venv\Scripts\python.exe translate_xl.py --sentence "Hello, how are you?"
```

## BTC market-state model

`train_btc.py` (`config_btc.py`) trains the Model A causal Transformer on
1-minute BTC OHLCV data from `C:/Users/Public/Documents/BTCData/btc_unified.db`.
It predicts 5/15/60-minute-ahead log returns, direction (3-class), and
realized volatility using 31 causal features. Splits are chronological
(70/15/15) with a 60-row embargo; checkpoints land in `checkpoints_btc/` and
logs in `logs/training_btc.log`. Run it only when the GPU is free:

```powershell
.\venv\Scripts\python.exe train_btc.py
```
