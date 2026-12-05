from airflow.providers.telegram.hooks.telegram import TelegramHook
from airflow.sdk import BaseNotifier


class TelegramNotifier(BaseNotifier):
    template_fields = ("message",)
    
    def __init__(self, message: str, telegram_conn_id: str = "telegram_alerts"):
        super().__init__()
        self.telegram_conn_id = telegram_conn_id
        self.message = message
    
    def notify(self, context):
        hook = TelegramHook(telegram_conn_id=self.telegram_conn_id)
        hook.send_message({"text": self.message})
