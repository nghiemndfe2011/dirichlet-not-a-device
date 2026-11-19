# Data

No data are redistributed in this repository. All datasets are public and must be obtained from their providers under their own terms.

| Dataset | Used for | Source | Terms | Cite |
|---|---|---|---|---|
| CIC IoT-DIAD 2024 (flow-based and packet-based features) | Main text, appendix | https://www.unb.ca/cic/datasets/iot-diad-2024.html (registration form required) | As stated by CIC/UNB | Rabbani et al., IEEE Internet of Things Journal 12(10), 13625–13643, 2025, doi:10.1109/JIOT.2024.3522863 |
| ToN-IoT (Network: Processed and Train_Test datasets) | Main text, appendix | https://research.unsw.edu.au/projects/toniot-datasets | Free for academic use; ask the authors for commercial use | Alsaedi et al., IEEE Access 8, 165130–165150, 2020, doi:10.1109/ACCESS.2020.3022862, and the papers listed on the dataset page |
| N-BaIoT | Appendix only | https://archive.ics.uci.edu/dataset/442 | CC BY 4.0 | Meidan et al., IEEE Pervasive Computing 17(3), 12–22, 2018, doi:10.1109/MPRV.2018.03367731 |

`notebooks/01_data_setup_colab.ipynb` downloads these datasets (ToN-IoT must be downloaded manually from the SharePoint link given in the notebook), converts every CSV to parquet and writes SHA-256 checksums. Its sections on Edge-IIoTset and NF-v3 are not needed for this paper and can be skipped.

## Expected layout under `--base`

```
<base>/02_data/parquet/iot-diad-2024/...     CSV files of CIC IoT-DIAD 2024 converted to parquet (both feature folders)
<base>/02_data/parquet/ton-iot/...           ToN-IoT Network files converted to parquet
<base>/02_data/parquet/nbaiot/...            optional (appendix)
```

`src/p02_build.py` reads these folders and writes `<base>/02_data/derived/data-v1.1/`.

## Processing decisions (see Sect. 4 of the paper)

- **IoT-DIAD flows.** The flow files carry neither a usable label nor a device identifier. Both are derived from the packet captures of the same recording session: a flow is an attack if an endpoint is an attacker node of the testbed (identified by MAC prefix), and it is assigned to the device at its non-attacker endpoint through a per-session IP-to-device map accepted only if at least 90% of the packets of that address belong to one device. Only benign, DDoS, DoS and Mirai recordings are used; recordings whose flow-level attack share is below half of the packet-level share are flagged unreliable and excluded.
- **ToN-IoT.** Labels as shipped. The device is the endpoint that is not one of the ten attacker hosts.
- **All datasets.** Addresses, ports, flow identifiers and timestamps are used only to label, partition and order the data, never as model inputs. String fields with more than 64 distinct values are dropped.
