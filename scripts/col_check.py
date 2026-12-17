import csv, glob, os
from collections import defaultdict

PATH = "/home/dhanush2026/dhanush2026/AI_IDS_2/Dataset_ORG/MERGED_CSV/"

OFFICIAL = ["flow_duration","Header_Length","Protocol Type","Duration","Rate","Srate","Drate",
 "fin_flag_number","syn_flag_number","rst_flag_number","psh_flag_number","ack_flag_number",
 "ece_flag_number","cwr_flag_number","ack_count","syn_count","fin_count","urg_count","rst_count",
 "HTTP","HTTPS","DNS","Telnet","SMTP","SSH","IRC","TCP","UDP","DHCP","ARP","ICMP","IPv","LLC",
 "Tot sum","Min","Max","AVG","Std","Tot size","IAT","Number","Magnitue","Radius","Covariance",
 "Variance","Weight"]
ALIAS = {"time_to_live": "duration", "magnitude": "magnitue"}   # known renamed columns

groups = defaultdict(list)
for f in sorted(glob.glob(os.path.join(PATH, "*.csv"))):
    with open(f, newline="", encoding="utf-8-sig") as fh:
        header = tuple(c.strip() for c in next(csv.reader(fh)))
    groups[header].append(os.path.basename(f))

print("CSV files found:", sum(len(v) for v in groups.values()), "| distinct headers:", len(groups))

for i, (hdr, files) in enumerate(groups.items(), 1):
    print(f"\n--- Header {i}: {len(files)} file(s), {len(hdr)} columns ---")
    print("Files:", files if len(files) <= 6 else files[:3] + ["..."] + files[-3:])
    print("Columns:", list(hdr))
    have = {ALIAS.get(c.lower(), c.lower()) for c in hdr}
    print("Missing vs official 46:", [c for c in OFFICIAL if c.lower() not in have])
    print("Extra (not in official 46):",
          [c for c in hdr if ALIAS.get(c.lower(), c.lower()) not in {o.lower() for o in OFFICIAL}])