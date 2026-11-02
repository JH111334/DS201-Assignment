# DL-ASSIGNMENT

Bài thực hành của Hoàng Nguyễn Minh Khang — 24520735. Mỗi thư mục có notebook và kết quả đánh giá.

- [BTTH2](BTTH2/24520735-HoangNguyenMinhKhang.ipynb): LeNet trên MNIST; GoogLeNet, ResNet18 và pretrained ResNet50 trên VinaFood21.
- [BTTH3](BTTH3/24520735-HoangNguyenMinhKhang.ipynb): LSTM, GRU trên UIT-VSFC và BiLSTM trên PhoNER.

Các file mẫu LeNet, bộ đọc MNIST, LSTM, bộ đọc UIT-VSFC, `assignment-1.py` và `assignment_1.py` được giữ nguyên. Notebook dùng validation tách từ train để chọn checkpoint; chuyển nhãn MNIST sang LongTensor.

Cài Python 3.12 rồi chạy `pip install --use-pep517 -r requirements.txt`. Mở notebook từ thư mục bài tương ứng. Kết quả trong `Results` lấy từ lần train đầy đủ; notebook dùng lại checkpoint khi có đủ file.

Đặt dữ liệu theo cấu trúc:

```text
BTTH2/data/VinaFood21/train/<tên lớp>/<ảnh>
BTTH2/data/VinaFood21/test/<tên lớp>/<ảnh>
BTTH3/datasets/UIT-VSFC/UIT-VSFC-train.json
BTTH3/datasets/UIT-VSFC/UIT-VSFC-dev.json
BTTH3/datasets/UIT-VSFC/UIT-VSFC-test.json
BTTH3/datasets/PhoNER/train.json
BTTH3/datasets/PhoNER/dev.json
BTTH3/datasets/PhoNER/test.json
```

[VinaFood21](https://drive.google.com/file/d/1UpZOf0XlwvB4rKpyZ35iwTA8oWHqDBbR/view) và [UIT-VSFC](https://drive.google.com/drive/folders/1rdcXNGt_3-QUvV8EtSvVsLMVeHmk6Yqk) lấy từ đề bài. [PhoNER](https://github.com/VinAIResearch/PhoNER_COVID19/tree/9af190aa76adcfad0a2d14fab9bcab2b252c9c2e/data/word) dùng các file JSONL `train_word.json`, `dev_word.json`, `test_word.json`, đổi tên theo cấu trúc trên. Kho này không chứa dữ liệu gốc, predictions từng mẫu và checkpoint.
