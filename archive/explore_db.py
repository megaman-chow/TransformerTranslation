import sqlite3

conn = sqlite3.connect(r'C:/Users/Public/Documents/BTCData/btc_unified.db')
cursor = conn.cursor()

# Get table info
cursor.execute('PRAGMA table_info(btc_price_data)')
print('btc_price_data columns:')
for row in cursor.fetchall():
    print(row)

# Get row count
cursor.execute('SELECT COUNT(*) FROM btc_price_data')
print('\nTotal rows:', cursor.fetchone()[0])

# Get sample data
cursor.execute('SELECT * FROM btc_price_data LIMIT 5')
print('\nSample rows:')
for row in cursor.fetchall():
    print(row)

# Check other tables
cursor.execute('SELECT * FROM metadata')
print('\nMetadata:')
for row in cursor.fetchall():
    print(row)

cursor.execute('SELECT * FROM data_sources')
print('\nData sources:')
for row in cursor.fetchall():
    print(row)

conn.close()
