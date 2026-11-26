# DS201-Assignment

Bài thực hành Deep Learning của Hoàng Nguyễn Minh Khang (24520735).

| Bài | Notebook bài làm | Đề bài và kết quả |
| --- | --- | --- |
| BTTH1 | [MLP trên MNIST](BTTH1/24520735-HoangNguyenMinhKhang.ipynb) | [Biểu đồ](BTTH1/%C4%90%E1%BB%81%20b%C3%A0i/Results) |
| BTTH2 | [LeNet, GoogLeNet và ResNet](BTTH2/24520735-HoangNguyenMinhKhang.ipynb) | [Đề bài](BTTH2/%C4%90%E1%BB%81%20b%C3%A0i/assignments.ipynb) · [Kết quả](BTTH2/%C4%90%E1%BB%81%20b%C3%A0i/Results) |
| BTTH3 | [LSTM, GRU và BiLSTM](BTTH3/24520735-HoangNguyenMinhKhang.ipynb) | [Đề bài](BTTH3/%C4%90%E1%BB%81%20b%C3%A0i/assignments.ipynb) · [Kết quả](BTTH3/%C4%90%E1%BB%81%20b%C3%A0i/Results) |
| BTTH4 | [Encoder–Decoder và attention](BTTH4/24520735-HoangNguyenMinhKhang.ipynb) | [Đề bài](BTTH4/%C4%90%E1%BB%81%20b%C3%A0i/Lab4_Demo.ipynb) · [Báo cáo](BTTH4/%C4%90%E1%BB%81%20b%C3%A0i/BaoCao_BTTH4_24520735.pdf) · [Kết quả](BTTH4/%C4%90%E1%BB%81%20b%C3%A0i/Results) |

## Chạy notebook

Cài thư viện từ [requirements.in](requirements.in) bằng `python -m pip install -r requirements.in`. Mở notebook trong thư mục BTTH tương ứng. Tải checkpoint từ [GitHub Releases](https://github.com/JH111334/DS201-Assignment/releases/tag/labs-2026-11-03) và giải nén tại thư mục gốc của repo.

Đặt dữ liệu theo các đường dẫn

```text
BTTH1/data/MNIST/
BTTH2/data/VinaFood21/train/<lớp>/<ảnh>
BTTH2/data/VinaFood21/test/<lớp>/<ảnh>
BTTH3/datasets/UIT-VSFC/UIT-VSFC-train.json
BTTH3/datasets/UIT-VSFC/UIT-VSFC-dev.json
BTTH3/datasets/UIT-VSFC/UIT-VSFC-test.json
BTTH3/datasets/PhoNER/train.json
BTTH3/datasets/PhoNER/dev.json
BTTH3/datasets/PhoNER/test.json
BTTH4/data/small-{train,dev,test}.json
```

[VinaFood21](https://drive.google.com/file/d/1UpZOf0XlwvB4rKpyZ35iwTA8oWHqDBbR/view), [UIT-VSFC](https://drive.google.com/drive/folders/1rdcXNGt_3-QUvV8EtSvVsLMVeHmk6Yqk) và [PhoNER word-level JSONL](https://github.com/VinAIResearch/PhoNER_COVID19/tree/9af190aa76adcfad0a2d14fab9bcab2b252c9c2e/data/word), đổi tên ba file PhoNER thành train.json, dev.json và test.json

Notebook BTTH4 tải small-PhoMT theo đường dẫn trong đề. [Checkpoint BTTH4](https://github.com/JH111334/DS201-Assignment/releases/tag/btth4) giải nén tại gốc repo.

## Nguồn và điều kiện sử dụng

PhoNER, Truong, Dao và Nguyen, [COVID-19 Named Entity Recognition for Vietnamese, NAACL 2021](https://aclanthology.org/2021.naacl-main.173/)

Dự đoán phân loại được lưu theo row_id và nhãn dự đoán, nhãn gốc PhoNER giữ tại máy theo [điều kiện sử dụng](https://github.com/VinAIResearch/PhoNER_COVID19/blob/9af190aa76adcfad0a2d14fab9bcab2b252c9c2e/README.md)

Mã bài làm dùng [giấy phép MIT](LICENSE). Mẫu giảng viên và dữ liệu nguồn giữ điều khoản của tác giả.
