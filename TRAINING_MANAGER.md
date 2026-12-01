# Training Manager

A simple session management system for training with auto-resume capability.

## OPUS-100 from-scratch model: resume and Telegram

The current trainer uses `checkpoints_opus100_scratch_v3/latest.pt` and resumes
from the next completed epoch. The `resume_translation_training.ps1` launcher
checks for an existing run and logs output to `logs/training_improved.log`. Telegram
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

`train_improved.py` trains the English-to-French Transformer from random
initialization. It uses OPUS-100 data and the separate tokenizers in
`tokenizers_opus100_scratch_v3/`; it does not load pretrained translation
weights. The latest checkpoint is saved at epoch boundaries in
`checkpoints_opus100_scratch_v3/latest.pt`, and the lowest validation-loss
checkpoint is kept as `best.pt` in the same directory.

Run or resume training in the foreground with:

```powershell
.\venv\Scripts\python.exe train_improved.py
```

Use `resume_translation_training.ps1` for logged launch with duplicate-process
protection. The scheduled task, when Defender permits the installer and the user
registers it, calls this launcher at sign-in. Training continues only while the
machine is on; sign-in after a restart resumes from the latest completed epoch.

For translation, use `translate_improved.py`; `translate.py` still targets the
original model and its checkpoint:

```powershell
.\venv\Scripts\python.exe translate_improved.py --sentence "Hello, how are you?"
```
