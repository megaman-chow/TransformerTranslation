"""
Telegram Notification Module
=============================
Sends training updates to Telegram bot.
"""

import os
import requests
from dotenv import load_dotenv
from pathlib import Path

# Load environment variables
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(env_path)

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("CHAT_ID")

def send_message(message: str, parse_mode: str | None = None) -> bool:
    """
    Send a message to Telegram.

    Args:
        message: The message to send
        parse_mode: 'Markdown' or 'HTML' for formatting

    Returns:
        True if successful, False otherwise
    """
    if not TELEGRAM_BOT_TOKEN or not CHAT_ID:
        print("Telegram credentials not configured; notification skipped")
        return False

    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        data = {
            "chat_id": CHAT_ID,
            "text": message,
            "disable_web_page_preview": True
        }
        if parse_mode:
            data["parse_mode"] = parse_mode
        response = requests.post(url, json=data, timeout=10)
        response.raise_for_status()
        return True
    except Exception as e:
        # Do not print request details: HTTP errors can contain the bot-token URL.
        print(f"Telegram notification failed ({type(e).__name__}); training will continue")
        return False


def notify_training_event(message: str) -> bool:
    """Send a short, plain-text training event without affecting the run."""
    return send_message(message, parse_mode=None)

def notify_training_start(config):
    """Send notification when training starts"""
    message = f"""
🚀 *Training Started*

📊 *Configuration:*
• Dataset: {config.DATASET_NAME}/{config.DATASET_CONFIG}
• Model: d_model={config.D_MODEL}, layers={config.NUM_LAYERS}
• Parameters: ~38.8M
• Epochs: {config.NUM_EPOCHS}
• Learning Rate: {config.LEARNING_RATE}
• Batch Size: {config.BATCH_SIZE}
• Dropout: {config.DROPOUT}
• Weight Decay: 0.01

⏱️ Estimated time: ~15-16 hours
"""
    send_message(message)

def notify_epoch_start(epoch, total_epochs):
    """Send notification when an epoch starts"""
    message = f"""
📝 *Epoch {epoch}/{total_epochs} Started*
"""
    send_message(message)

def notify_epoch_complete(epoch, total_epochs, train_loss, train_perplexity, val_loss, val_perplexity, duration_minutes):
    """Send notification when an epoch completes"""
    message = f"""
✅ *Epoch {epoch}/{total_epochs} Complete*

📈 *Metrics:*
• Train Loss: {train_loss:.4f} | Perplexity: {train_perplexity:.2f}
• Val Loss: {val_loss:.4f} | Perplexity: {val_perplexity:.2f}
• Duration: {duration_minutes:.1f} minutes

💾 Checkpoint saved
"""
    send_message(message)

def notify_best_checkpoint(epoch, val_perplexity, val_loss):
    """Send notification when a new best checkpoint is saved"""
    message = f"""
🏆 *New Best Checkpoint!*

• Epoch: {epoch}
• Val Perplexity: {val_perplexity:.2f}
• Val Loss: {val_loss:.4f}
"""
    send_message(message)

def notify_early_stopping(epoch, best_perplexity):
    """Send notification when early stopping is triggered"""
    message = f"""
🛑 *Early Stopping Triggered*

• Stopped at epoch: {epoch}
• Best Val Perplexity: {best_perplexity:.2f}
• No improvement for 3 consecutive epochs
"""
    send_message(message)

def notify_training_complete(total_epochs, best_perplexity, total_time_hours):
    """Send notification when training completes"""
    message = f"""
🎉 *Training Complete!*

📊 *Final Results:*
• Total Epochs: {total_epochs}
• Best Val Perplexity: {best_perplexity:.2f}
• Total Time: {total_time_hours:.1f} hours

💾 Best checkpoint saved to: `checkpoints_gpt_v2/best.pt`
"""
    send_message(message)

def notify_error(error_message):
    """Send notification when an error occurs"""
    message = f"""
❌ *Training Error*

```
{error_message}
```

⚠️ Training stopped due to error
"""
    send_message(message)
