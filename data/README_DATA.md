# Data Provenance & Download Instructions

## Files in `data/raw/`

| File | Description |
|------|-------------|
| `device_mapping.csv` | Maps device name → IP address for the YourThings IoT dataset. Columns: `device_name, ip_address`. 31 device classes used. |
| `device_mapping_ncsu.csv` | Maps device name → IP address for the NCSU IoT dataset. Columns: `Device, IP`. 10 device classes used. |

---

## Large datasets (download separately)

### UNSW YourThings Dataset (`10/`)

**Source:** YourThings Data 
**File on disk:** `iot_traffic20180410.tgz` (≈12.5 GB) + extracted PCAP chunk directory `10/`

**Format:** Directory of 5-minute PCAP chunks named `eth1-20180410.HHMM.*`, covering a full day (2018-04-10) of traffic from 65 IoT devices on a controlled testbed network.

**Download:** The YourThings dataset can be downloaded [here](https://yourthings.info/data/). 

This project uses only the first PCAP file from the dataset recorded on April 10th, 2018. The file name is `iot_traffic20180410.tgz`.

```bash
# Place the archive at the project root, then extract:
tar -xzf iot_traffic20180410.tgz
# This produces the 10/ directory of PCAP chunks.
```

Alternatively, set `CHUNK_DIR` in `notebooks/main.ipynb` cell 1 to point to any compatible directory of PCAP files and update `CHUNK_GLOB` to match the filename pattern.

---

### NCSU IoT Dataset (`ncsu_data/`)

**Source:** NC State University IoT Network Traffic Dataset  
**Format:** Individual PCAP files named `capture_*.pcap`, one per device session.

**Download:** The NCSU dataset can be found [here](https://privacy-datahub.csc.ncsu.edu/publication/ahmed-pets-2021/). Download NCSU IoT-Lab 2021 data; the device mapping is already stored in this repo. Once downloaded, place the PCAP files in `ncsu_data/` at the project root.

---

## Extraction caches (`extraction_cache/`, `extraction_cache_ncsu/`)

After a first successful run of a notebook, extracted features are cached as `.npz` / `.csv` files under `extraction_cache/` (YourThings) and `extraction_cache_ncsu/` (NCSU). These directories are gitignored. Subsequent notebook runs load from cache, skipping the slow PCAP-reading step.

Cache structure (auto-created):
```
extraction_cache/
└── start_0_end_all/
    ├── packet_sizes.npy
    ├── flow_df.csv
    ├── flow_traces.csv
    └── seq_200_nonzero_0_200_maxclass_500/
        ├── raw_byte_limit_256.npz
        └── header_byte_limit_256.npz
```

To force a full re-extraction from raw PCAPs, delete the relevant cache directory or set `USE_EXTRACTION_CACHE = False` in the notebook setup cell.
