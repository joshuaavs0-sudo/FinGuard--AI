import os
import random
import pandas as pd
import numpy as np
from faker import Faker

fake = Faker()
Faker.seed(42)
np.random.seed(42)
random.seed(42)

def generate_finguard_dataset(num_users=100, num_transactions=1000):
    os.makedirs("data", exist_ok=True)
    
    print("Generating users...")
    users = [f"USR_{1000 + i}" for i in range(num_users)]
    
    # 1. Transactions Dataset
    print("Generating financial transactions...")
    transactions = []
    for i in range(num_transactions):
        sender = random.choice(users)
        receiver = random.choice([u for u in users if u != sender])
        amount = round(random.uniform(10.0, 50000.0), 2)
        timestamp = fake.date_time_this_year().isoformat()
        
        is_fraud = 1 if (amount > 35000 and random.random() > 0.3) else 0
        
        transactions.append({
            "transaction_id": f"TXN_{100000 + i}",
            "sender_id": sender,
            "receiver_id": receiver,
            "amount": amount,
            "timestamp": timestamp,
            "is_fraud": is_fraud
        })
        
    df_txns = pd.DataFrame(transactions)
    df_txns.to_csv("data/transactions.csv", index=False)
    
    # 2. Communications & Chat Dataset
    print("Generating communication transcripts...")
    suspicious_phrases = [
        "transfer the offshore funds before midnight",
        "use the unmonitored channel for the approval",
        "the package is ready for clearance quietly",
        "split the deposit across three accounts to bypass audit"
    ]
    normal_phrases = [
        "please review the Q3 financial audit report",
        "schedule the weekly team sync for tomorrow",
        "sending the updated invoice for approval",
        "thanks for sending the meeting notes"
    ]
    
    comms = []
    for i in range(300):
        sender = random.choice(users)
        receiver = random.choice([u for u in users if u != sender])
        
        if random.random() < 0.2:
            text = random.choice(suspicious_phrases)
            risk_label = "HIGH"
        else:
            text = random.choice(normal_phrases)
            risk_label = "LOW"
            
        comms.append({
            "comm_id": f"COMM_{2000 + i}",
            "sender_id": sender,
            "receiver_id": receiver,
            "channel": random.choice(["AUDIO_CALL_TRANSCRIPT", "CHAT_LOG", "EMAIL"]),
            "content": text,
            "risk_label": risk_label,
            "timestamp": fake.date_time_this_year().isoformat()
        })
        
    df_comms = pd.DataFrame(comms)
    df_comms.to_csv("data/communications.csv", index=False)
    
    print("\n✅ Dataset generation complete! Files saved in './data/'")

if __name__ == "__main__":
    generate_finguard_dataset()