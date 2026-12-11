# Dataset Notes: UNSW-NB15 (training/testing partition)

**Source:** UNSW Canberra Cyber Range Lab. Cite: Moustafa & Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection systems", MilCIS 2015.

## Shape
- Train: 175,341 rows x 45 columns
- Test: 82,332 rows x 45 columns
- No missing values
- No IP, port or timestamp columns in these files (they exist only in the 4 raw part files)

## Data quality findings
- Exact duplicate rows: train 67,601 (38.6%), test 26,387
- Duplicate share per class (train): Generic 89.5%, DoS 69.0%, Exploits 40.6%, Reconnaissance 28.3%, Normal 7.3%
- Rows with identical features but different labels: train 8,472, test 2,574
- Unique test rows also present in train: 2,030 of 55,945 (3.6%)
- Unique train rows after exact-duplicate removal: 107,740

## Class imbalance (unique train rows)
Normal 51,890 | Exploits 19,844 | Fuzzers 16,150 | Reconnaissance 7,522 | Generic 4,181 | DoS 3,806 | Analysis 1,594 | Backdoor 1,535 | Shellcode 1,091 | Worms 127

## Other observations
- `proto` has 133 unique values, `service` 13, `state` 9
- Traffic volume columns are heavily skewed (sbytes median 430, max 12.9M)

## Cleaning decisions (Day 3)
- Drop `id`; remove exact duplicates; remove train/test overlap; fit encoders on train only

## Cleaning results
- After exact-duplicate removal: train 107,740, test 55,945
- Train rows with conflicting labels dropped: 8,472 (train now 99,268)
- Test rows also present in train removed: 2,030 (test now 53,915)
- Heaviest conflict loss: Analysis 75%, Backdoor 74%, DoS 35%. These classes are partly indistinguishable with the available features.
- Test conflicts deliberately kept, so test scores are not inflated.

## Feature analysis (train, 61 encoded features)
- No constant columns.
- 11 pairs with |r| > 0.95, e.g. is_ftp_login/ct_ftp_cmd (1.00), proto_tcp/swin (1.00), swin/dwin (0.98), trans_depth/ct_flw_http_mthd (0.96).
- Highest mutual information with attack class: sbytes 0.81, dbytes 0.66, smean 0.57, dmean 0.54, sttl 0.53, ct_state_ttl 0.47, dttl 0.47.
- Lowest: is_sm_ips_ports, service_ftp, service_snmp (about 0).
- Caution: TTL features rank high and may reflect the lab testbed rather than general attack behaviour.
- Plan: XGBoost uses all features. Isolation Forest tested with and without ct_ftp_cmd, swin, dwin, ct_flw_http_mthd, proto_udp.