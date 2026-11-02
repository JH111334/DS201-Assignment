[BTTH1](BTTH1/24520735-HoangNguyenMinhKhang.ipynb), MLP 1 lớp và 3 lớp trên MNIST, SGD, đánh giá bốn độ đo và từng chữ số

[BTTH2](BTTH2/24520735-HoangNguyenMinhKhang.ipynb), LeNet trên MNIST, GoogLeNet, ResNet18 và pretrained ResNet50 trên VinaFood21

[BTTH3](BTTH3/24520735-HoangNguyenMinhKhang.ipynb), LSTM và GRU phân loại topic trên UIT-VSFC, BiLSTM gán nhãn PhoNER

[Tải checkpoint và ZIP nộp BTTH1](https://github.com/JH111334/DL-ASSIGNMENT/releases/tag/labs-2026-11-03), giải nén checkpoint vào thư mục repo, file SHA256SUMS đối chiếu từng gói

Các file mẫu LeNet, bộ đọc MNIST, LSTM, bộ đọc UIT-VSFC và hai file assignment được giữ nguyên, notebook dùng validation tách từ train để chọn checkpoint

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
```

[VinaFood21](https://drive.google.com/file/d/1UpZOf0XlwvB4rKpyZ35iwTA8oWHqDBbR/view), [UIT-VSFC](https://drive.google.com/drive/folders/1rdcXNGt_3-QUvV8EtSvVsLMVeHmk6Yqk) và [PhoNER word-level JSONL](https://github.com/VinAIResearch/PhoNER_COVID19/tree/9af190aa76adcfad0a2d14fab9bcab2b252c9c2e/data/word), đổi tên ba file PhoNER thành train.json, dev.json và test.json

PhoNER, Truong, Dao và Nguyen, [COVID-19 Named Entity Recognition for Vietnamese, NAACL 2021](https://aclanthology.org/2021.naacl-main.173/)

Dự đoán phân loại được lưu theo row_id và nhãn dự đoán, nhãn gốc PhoNER giữ tại máy theo [điều kiện sử dụng](https://github.com/VinAIResearch/PhoNER_COVID19/blob/9af190aa76adcfad0a2d14fab9bcab2b252c9c2e/README.md)
