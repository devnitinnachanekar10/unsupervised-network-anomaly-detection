# Unsupervised Anomaly Detection System for Network Logs

## Objective
Build an unsupervised anomaly detection pipeline for network traffic logs using **Isolation Forest** and **Local Outlier Factor (LOF)** from `scikit-learn`, incorporating feature engineering, contributing-feature explanations, and 2D dimensionality reduction visualizations (**PCA** and **t-SNE**).

---

## Feature Engineering
From raw network flow logs (`timestamp`, `src_ip`, `dst_port`, `bytes_sent`, `bytes_received`, `duration_ms`, `status_code`), the pipeline engineers:
* **Traffic & Rate Ratios:** `total_bytes`, `byte_ratio`, `bytes_per_ms`, and `is_error_status` (`status_code >= 400`).
* **Time-Window Aggregations (`1min` rolling per `src_ip`):** `win_req_rate`, `win_total_bytes`, `win_avg_bytes`, `win_bytes_sent`, and `win_error_count`.
* **Temporal Context:** `hour_of_day`.

---

## Models & Results
* **Total Records Analyzed:** `1,035`
* **Isolation Forest Anomalies:** `37`
* **Local Outlier Factor (LOF) Anomalies:** `37`
* **Combined Anomalies:** `62`
* **Interpretability:** Top anomalies are ranked by combined score and explained using standardized feature deviations (`z`-scores) such as `byte_ratio`, `bytes_per_ms`, `duration_ms`, and rolling window metrics.

---

## Visualization (PCA & t-SNE)
![PCA and t-SNE Anomaly Clusters](anomaly_clusters.png)

---

## How to Run
```bash
pip install numpy pandas scikit-learn matplotlib
python anomaly_detector.py
