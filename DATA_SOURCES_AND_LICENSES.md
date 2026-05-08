# Data Sources and License Checklist

This repository includes benchmark/synthetic-style datasets under `raw/`. Before publishing the repository publicly, verify and document each source license.

| Folder | File(s) | License/source information included in this package | GitHub action |
|---|---|---|---|
| `raw/archive1/` | `retail_user_behavior_100k.csv` | `dataset-metadata.json` lists Kaggle ID `noopurbhatt/retail-intelligence-100k-user-behavior-dataset` and license `CC0-1.0`. | Public redistribution is likely okay under CC0, but keep the metadata and cite the dataset. |
| `raw/archive2/` | `customers.csv`, `orders.csv`, `monthly_revenue.csv`, `product_summary.csv` | No license metadata found in the submitted package. | Verify source and license before public redistribution; otherwise remove these raw files and provide download instructions. |
| `raw/archive4/` | `WA_Fn-UseC_-Telco-Customer-Churn.csv` | No license metadata found in the submitted package. | Verify source and license before public redistribution; otherwise remove this raw file and provide download instructions. |

The manuscript should continue to describe the data as benchmark/synthetic-style and avoid claims of real-retailer deployment evidence unless the provenance is verified.
