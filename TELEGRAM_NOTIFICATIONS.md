# Telegram Notifications Setup

## Overview

The OPUS-100 translation trainer sends Telegram updates to the configured chat for run and epoch starts, 20% progress milestones, validation results, best-checkpoint updates, completion, and errors. Delivery is best-effort; Telegram/network failures do not stop training.

## Configuration

**Environment Variables** (stored in `.env`):
- `TELEGRAM_BOT_TOKEN`: Your bot's API token
- `CHAT_ID`: Your Telegram group/chat ID (should be numeric, e.g., `-1004446180835`)

## Notification Events

The following events trigger Telegram notifications:

### 1. Training Start 🚀
- Full configuration details
- Model architecture
- Dataset information
- Hyperparameters
- Estimated training time

### 2. Epoch Start 📝
- Current epoch number
- Total epochs

### 3. Epoch Complete ✅
- Train loss and perplexity
- Validation loss and perplexity
- Epoch duration in minutes
- Checkpoint saved confirmation

### 4. New Best Checkpoint 🏆
- Epoch number
- Validation perplexity
- Validation loss

### 5. Early Stopping 🛑
- Stopped epoch
- Best validation perplexity
- Reason (no improvement for 3 epochs)

### 6. Training Complete 🎉
- Total epochs completed
- Best validation perplexity
- Total training time in hours
- Checkpoint location

### 7. Training Error ❌
- Error message
- Stack trace
- Warning that training stopped

## Usage

The notifications are automatic - no manual intervention needed. Just ensure:

1. `.env` file exists with valid credentials
2. Telegram bot is added to your group
3. Bot has permission to send messages

## Testing Notifications

To test if notifications are working, you can run:

```python
from src.telegram_notifier import send_message
send_message("Test notification from training system")
```

## Troubleshooting

### No notifications received
1. Check `.env` file exists and has correct values
2. Verify `CHAT_ID` is numeric (not `@username`)
3. Ensure bot is added to the group
4. Check bot has "Send Messages" permission
5. Check training log for error messages

### Invalid CHAT_ID
The CHAT_ID should be a numeric value like `-1004446180835`, not a username like `@TransformerTraining`.

To get your group ID:
1. Add @userinfobot to your group
2. Send `/start` to the bot
3. It will reply with your chat ID

### Bot token invalid
1. Create a new bot via @BotFather on Telegram
2. Copy the token (format: `123456789:ABCdefGHIjklMNOpqrsTUVwxyz`)
3. Update `.env` file

## Security

⚠️ **Important Security Notes:**
- Never commit `.env` to version control (it's in `.gitignore`)
- Never share your bot token publicly
- Rotate tokens if compromised
- Use separate bot for each project/environment

## Files

- `src/telegram_notifier.py` - Notification module
- `.env` - Environment variables (excluded from git)
- `train_improved.py` - OPUS-100 translation training notifications
- `train_gpt.py` - GPT training notifications
- `.gitignore` - Prevents `.env` from being committed

## Future Enhancements

Possible additions:
- Progress notifications every N batches
- Memory/CPU usage alerts
- ETA for completion
- Graph generation (loss curves)
- Custom notification schedules
- Multiple notification channels (email, Discord, etc.)
