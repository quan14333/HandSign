# Tóm tắt tối ưu HandSign (04/12/2026)

## Tổng quan

Mục tiêu là rút ngắn thời gian nhận diện và chấm video ký hiệu mà vẫn giữ kết quả chấm nhất quán. Phạm vi gồm nạp VideoMAE, suy luận CUDA/FP16, tái sử dụng phân phối DTW tham chiếu, đo từng công đoạn, kiểm tra điều kiện ghi hình và API upload. Máy thử nghiệm dùng NVIDIA GeForce RTX 2050 4 GB; GPU venv độc lập dùng PyTorch 2.14.1+cu126, NumPy 1.26.4 và Pillow 11.3.0. Không huấn luyện lại model, thay checkpoint, giảm số frame của DTW hoặc đổi công thức điểm.

| Hạng mục | Trước | Sau |
| --- | --- | --- |
| Model initialization | Nạp khi gọi nhận diện đầu tiên | API nạp một lần lúc khởi động; lần nạp lạnh đo được 32.0853 s trên một tiến trình, nên cần chờ API sẵn sàng |
| GPU inference | Suy luận trên CPU | Ưu tiên `cuda:0` nếu dùng được, giữ đường chạy CPU khi CUDA không khả dụng; GPU mặc định FP32 trong GPU venv |
| FP16 | FP32 | `HANDSIGN_GPU_PRECISION=fp16` bật autocast cho forward trên CUDA; **tắt mặc định** và fallback CPU vẫn FP32 |
| DTW cache | Tính lại phân phối tham chiếu giữa các request | Cache tiến trình 64 mục, khóa và kiểm tra nội dung toàn bộ template, calibration và giao thức; `HANDSIGN_CACHE_REFERENCE_DTW=1` mới bật |
| MediaPipe | Tạo bộ landmarker cho mỗi video API | Có tùy chọn tái sử dụng với khóa tuần tự; `HANDSIGN_REUSE_LANDMARKERS=1` mới bật, chưa chứng minh lợi ích ổn định nên demo để tắt |
| Quality gate | Đánh giá thiếu mốc tay/mặt dễ gây điểm không phù hợp | Thiếu tay bắt buộc trả `RECORD_AGAIN`; thiếu metadata/chấm tay độc lập có thể trả `NEEDS_REVIEW`; metadata nét mặt hiện chưa được giảng viên xác nhận |
| API / Website demo | HandSign phục vụ bài học và chấm video | API nạp sẵn model, nhận multipart video và trả điểm; frontend/backend SignMate đã khởi động và health pass, nhưng chưa xác minh luồng upload qua trình duyệt từ đầu đến cuối trong phiên terminal cách ly |

## Benchmark và điều kiện đo

Bảng sau chỉ dùng **một bộ đo sau khi sửa GPU venv độc lập**: bảy video mẫu cố định theo SHA-256 trong `artifacts/gpu_validation/manifest.json`; mỗi clip/chế độ có một warm-up và ba request đo, thứ tự GPU FP32/FP16 luân phiên. DTW cache bật, MediaPipe pool tắt, batch 1; đồng bộ CUDA quanh forward và request. CPU/GPU là tiến trình riêng, nên chênh lệch còn chịu ảnh hưởng tải máy/MediaPipe. Đơn vị là giây, **median thời gian toàn pipeline**; số gốc ở `isolated_suite_summary.json` và hai file suite tương ứng.

| Clip | CPU FP32 | GPU FP32 | GPU FP16 |
| --- | ---: | ---: | ---: |
| An ủi | 2.8120 | 4.5096 | 4.1884 |
| Biết | 2.5582 | 3.6923 | 3.5733 |
| Băn khoăn | 2.6828 | 1.4889 | 1.3441 |
| Chúng ta | 1.1061 | 1.0645 | 1.0446 |
| Con gấu | 2.4424 | 1.2884 | 1.0733 |
| Cơ thể | 3.1958 | 1.6790 | 1.5169 |
| Lây bệnh | 3.2470 | 1.8050 | 1.6513 |

GPU FP16 nhanh hơn GPU FP32 ở **7/7** median clip, nhanh hơn CPU ở **5/7**; CPU nhanh hơn ở **An ủi** và **Biết**. `Chúng ta` dừng trước VideoMAE, nên chênh lệch của clip này không thể quy cho GPU. Với các request thực sự gọi model trong **chính bộ đo trên**, median công đoạn VideoMAE là CPU **1.4020 s**, GPU FP32 **0.2688 s**, GPU FP16 **0.1091 s**; MediaPipe lần lượt **0.9922 / 1.1488 / 1.1532 s**. Median công đoạn và median request lấy từ tập request khác nhau, không cộng chúng để ra tổng. Phép thử một clip riêng (`docs/cuda-benchmark.md`, bảy mẫu warm mỗi mode) cho VideoMAE riêng **4.2746 / 0.2065 / 0.0603 s** và pipeline **4.2452 / 4.4066 / 2.0015 s**: đây là **phiên đo khác**, không dùng làm baseline cho bảng bảy clip.

Đo cache **theo cặp trong từng tiến trình** trên `Băn khoăn` của GPU venv độc lập (`isolated_cache_summary.json`): 31 template cần 465 DTW tham chiếu và 31 DTW với người học, tổng **496** khi cache tắt hoặc lần đầu cache bật; sau khi làm nóng còn **31** lượt/request. Với một warm-up và hai cặp đo tiếp theo mỗi chế độ, median pipeline GPU FP32 **4.2711 → 3.1659 s**, GPU FP16 **8.2325 → 4.2919 s**. DTW tương ứng **1.0400 → 0.0566 s** và **3.9520 → 0.2042 s**. Số tuyệt đối thay đổi theo phiên/tải máy; đây là lợi ích của cache sau lần đầu cho nhãn có nhiều template, không phải tốc độ chung cho mọi nhãn.

## Kiểm thử, giới hạn và quyết định

- GPU environment **PASS** (`pip check`, verifier với model thật trên `cuda:0`); CPU fallback trong cùng GPU venv với CUDA bị ẩn chạy FP32, không cấp phát CUDA và giữ điểm 88.98 ở mẫu `An ủi`.
- **21/21** lần ghép CPU/GPU giữ top-1, thứ tự top-5, trạng thái, quyết định, điểm tổng và điểm từng vùng; chênh xác suất top-5 lớn nhất **0.000496**. Cache off/on giữ đầu ra **6/6** cặp FP32 và **6/6** cặp FP16 trong phép đo độc lập. API upload HTTP thực tế trả 200/88.98 ở FP32 và FP16. GPU suite không OOM; PyTorch peak allocated **642,756,096 byte** (~613 MiB), peak reserved **717,225,984 byte** (~684 MiB), không phải tổng VRAM cả máy.
- Kiểm thử GPU liên quan trước đó đã qua: 8/8 recognizer, 5 evaluator-region và 2 runtime-optimization (cùng các subtest). Kiểm tra lại tập test liên quan trên CPU venv khi lập báo cáo: **26 passed, 12 subtests passed**; GPU dependency verifier không nạp model lần này: **PASS**. API `TestClient` chưa chạy trong GPU venv vì thiếu `httpx2` tùy chọn; HTTP Uvicorn thực tế đã được thử. Frontend/backend health pass ở phiên tích hợp; **chưa xác nhận thao tác web end-to-end** do trình duyệt không kết nối được cổng của terminal cách ly.
- **Demo: READY trong phạm vi bảy video mẫu đã kiểm tra** với model ấm, cache và FP16 bật riêng, MediaPipe pool tắt. **Production: NOT READY**: thiếu dữ liệu người học đa dạng, video thật ở nhánh `NEEDS_REVIEW`, đánh giá tải đồng thời/soak và tài nguyên lâu dài. Luồng giảng viên duyệt bài mới có hợp đồng đề xuất trong `docs/signmate-review-contract.md`, chưa triển khai.

Kết luận: **GPU environment PASS; demo có điều kiện READY; production NOT READY**. Các cờ FP16 và cache vẫn tắt mặc định trong mã nguồn.
