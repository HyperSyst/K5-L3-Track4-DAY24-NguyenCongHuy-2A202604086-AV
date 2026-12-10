# Báo cáo Day 24 · AV

- Nguyễn Công Huy · MSSV `2A202604086`
- Môi trường chạy gồm Python 3.11.0, NumPy 2.4.6, SciPy 1.15.2 có sẵn cho metric của mô phỏng, và Windows PowerShell. Các khối TODO/BONUS dùng NumPy và tiện ích `avsim`.
- Thí nghiệm chạy tại commit `4a4051f` với lời giải trong working tree. Commit chẩn đoán trước reveal `ea96bb6` lưu đúng phiên bản lời giải và chẩn đoán đã chạy, có fingerprint `18818572ce66`.
- Tệp đầu ra gồm [results.json](../../src/av/results.json), [A.csv](../../src/av/results/A.csv), [B.csv](../../src/av/results/B.csv), [C.csv](../../src/av/results/C.csv) và [runs.csv](../../src/av/results/runs.csv).
- Codex hỗ trợ triển khai các TODO và bonus, chạy test và thí nghiệm theo thứ tự của lab, tổng hợp đầu ra và soạn báo cáo.

## A · Lag và độ tươi

**Dự đoán ghi lúc 11:28:46 +07:00.** Trên tuning sạch, kỳ vọng điểm gãy ở lag 0,05–0,10 s vì chênh lệch trễ radar–LiDAR danh định 0,05 s: số scan bị bỏ sẽ giảm mạnh và RMSE vị trí giảm, rồi ít đổi khi tăng lag.

Các cột dưới đây là trung bình không trọng số theo bốn seed của mỗi split. `n_late` là số **phép đo** tracker bỏ vì timestamp cũ hơn trạng thái hiện tại, theo từng seed.

| Split | Mốc thời gian | Lag (s) | RMSE vị trí (m) | NIS trong dải (%) | HOTA (%) | Phép đo bị bỏ/seed |
|---|---|---:|---:|---:|---:|---:|
| Tuning sạch | Timestamp | 0,00 | 0,654 | 96,00 | 70,72 | 0 |
| Tuning sạch | Timestamp | 0,05 | 0,658 | 96,08 | 71,73 | 0 |
| Tuning sạch | Timestamp | **0,10** | **0,643** | 95,96 | 70,28 | 0 |
| Tuning sạch | Timestamp | 0,15 | 0,651 | 95,93 | 69,75 | 0 |
| Tuning sạch | Timestamp | 0,25 | 0,667 | 95,93 | 68,46 | 0 |
| Tuning sạch | Timestamp | 0,40 | 0,692 | 95,93 | 66,36 | 0 |
| Tuning sạch | Giờ đến | 0,15 | 0,712 | 96,06 | 66,05 | 0 |
| Eval có lỗi ẩn | Timestamp | **0,10** | **0,759** | 95,18 | 60,97 | 0 |

Runner chọn timestamp với lag 0,10 s vì RMSE tuning thấp nhất, dù HOTA đạt cực đại ở lag 0,05 s. Dự đoán xác định đúng khoảng chứa RMSE nhỏ nhất. Phần dự đoán về số đo bị bỏ sai vì `n_late = 0` ở mọi cấu hình. Tại các bước 0,05 s của runner, LiDAR và radar có thể về cùng bước dù có timestamp khác nhau. Chẳng hạn LiDAR đo ở 0 s và radar đo ở 0,05 s cùng đến ở 0,10 s, rồi được sắp theo timestamp ngay trong batch. Từ 0,10 đến 0,40 s, RMSE tăng từ 0,643 lên 0,692 m và HOTA giảm 3,92 điểm phần trăm. Khi lag tăng, runner phải dự báo tới hiện tại từ trạng thái có ít số đo mới hơn.

Trong bộ đệm, runner chỉ xử lý số đo có timestamp đủ cũ so với thời điểm hiện tại, rồi sắp các scan đã sẵn sàng theo timestamp. Nếu scan đến khi tracker đã đi qua timestamp của nó, tracker đếm và bỏ scan đó. Dùng giờ đến làm timestamp khiến scan ít bị loại vì thứ tự nhận, nhưng gắn tư thế tại thời điểm nhận cho phép đo phát sinh trước đó.

Với vận tốc ego giả định không đổi 11 m/s, chênh lệch radar–LiDAR 0,05 s tương ứng với `v × Δt = 11 × 0,05 = 0,55 m` dịch chuyển dọc của ego. Nếu dùng giờ đến cho LiDAR có trễ danh định 0,10 s, ego đi khoảng 1,10 m trong thời gian này. Đây là phép tính minh họa theo vận tốc dọc, còn RMSE đo sai số vị trí track sau hợp nhất.

## B · Quỹ đạo và quyết định

**Dự đoán ghi lúc 11:28:47 +07:00.** Trên tuning sạch, dự đoán đa mode giảm FDE 6 s nhờ ràng buộc làn và minFDE thấp hơn FDE của mode có xác suất cao nhất. Ngưỡng p* thấp tăng số lần bắt được cắt làn nhưng cũng tăng báo giả.

CV ngoại suy vị trí theo vận tốc hiện tại. CTRV lấy tốc độ quay từ thay đổi hướng trong lịch sử vận tốc, sau đó tích phân vận tốc với tốc độ quay giảm dần. Đa mode chiếu track sang hệ tọa độ dọc và ngang đường, tạo quỹ đạo giữ làn và đổi làn bằng đa thức bậc năm, rồi gán xác suất dựa trên vận tốc ngang. Mô hình được chọn theo FDE trung bình tại 6 s trên tuning. Ngưỡng cảnh báo được chọn riêng theo chi phí của đa mode, `4 × số lần bỏ sót + số lần báo giả`.

ADE dùng 12 mốc cách nhau 0,5 s của mode có xác suất cao nhất. FDE đo ở từng horizon được báo cáo. Miss nghĩa là FDE tại 6 s trên 2 m. `minFDE` đo sai số mốc 6 s của mode gần quỹ đạo thật nhất. `brier-minFDE` cộng thêm `(1 − p_best)²` vào sai số đó. Chênh lệch giữa hai chỉ số cho biết mức phạt xác suất của mode gần nhất. Muốn đánh giá hiệu chỉnh xác suất cần thêm tần suất xảy ra theo từng nhóm xác suất và nhiều mẫu hơn.

Cảnh báo xét một mode có xác suất ít nhất bằng `p*`, đưa tâm xe đang ở ngoài làn ego vào làn trong 3 s và thỏa điều kiện TTC dưới 3 s. Một cảnh báo được tính đúng khi track ghép với xe cắt làn và cảnh báo phát trong cửa sổ từ 3,5 s trước đến lúc xâm nhập.

| Split | Mô hình | ADE (m) | FDE 1 s (m) | FDE 3 s (m) | FDE 6 s (m) | Miss (%) | minFDE 6 s (m) | brier-minFDE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Tuning sạch | CV | 1,341 | 0,662 | 1,250 | 2,209 | 33,97 | 2,209 | 2,209 |
| Tuning sạch | CTRV | 2,354 | 0,724 | 1,966 | 4,758 | 59,33 | 4,758 | 4,758 |
| Tuning sạch | Đa mode | 0,746 | 0,412 | 0,683 | 1,206 | 18,77 | 0,791 | 0,944 |
| Eval có lỗi ẩn | CV | 1,502 | 0,766 | 1,390 | 2,461 | 36,55 | 2,461 | 2,461 |
| Eval có lỗi ẩn | CTRV | 2,554 | 0,845 | 2,151 | 5,068 | 61,65 | 5,068 | 5,068 |
| Eval có lỗi ẩn | Đa mode | 0,837 | 0,491 | 0,770 | 1,325 | 20,63 | 0,933 | 1,085 |

Lag giữ ở 0,10 s. Các ô là trung bình không trọng số của bốn giá trị theo seed. Mỗi mô hình có tổng 895 cặp track–mốc phát dự đoán trên tuning và 840 trên eval. FDE 6 s của đa mode thấp nhất trên tuning nên runner chọn mô hình này. Trên eval, `minFDE` 0,933 m của đa mode thấp hơn FDE mode đứng đầu 1,325 m; phạt xác suất làm chỉ số tăng thêm 0,152 theo công thức brier-minFDE. Đây là bằng chứng có các mode phụ gần quỹ đạo thật hơn trong một phần số mẫu.

| Split | p* | Lượt có cảnh báo đúng / tổng | Bỏ sót | Báo giả | Chi phí trung bình/seed |
|---|---:|---:|---:|---:|---:|
| Tuning | 0,05 | 4/4 | 0 | 51 | 12,75 |
| Tuning | **0,10** | **4/4** | **0** | **28** | **7,00** |
| Tuning | 0,20 | 3/4 | 1 | 26 | 7,50 |
| Tuning | 0,30 | 1/4 | 3 | 26 | 9,50 |
| Tuning | 0,50 | 1/4 | 3 | 25 | 9,25 |
| Eval | **0,10** | **4/4** | **0** | **23** | **5,75** |

Các cột đếm cộng qua bốn seed. Báo giả được đếm theo thời điểm phát cảnh báo mà runner xếp là sai. So với mốc 0,20, ngưỡng 0,10 thêm hai báo giả trên tuning và tránh một lần bỏ sót, giảm tổng chi phí từ 30 xuống 28. Hạ tiếp xuống 0,05 giữ 4/4 cảnh báo đúng và thêm 23 báo giả. Kết quả ủng hộ dự đoán về hướng đánh đổi, với số cảnh báo đúng bão hòa dưới 0,10. Trên eval, cảnh báo đúng đầu tiên sớm 0,20–0,55 s. ADE thấp vẫn đi cùng 23 thời điểm báo giả, vì quyết định còn phụ thuộc xác suất mode cắt làn, thời gian xâm nhập và TTC.

## C · Chẩn đoán

**Dự đoán ghi lúc 11:28:48 +07:00.** Trên tuning, bias tạo innovation cùng dấu, latency tạo phần dư cùng chiều đạo hàm đo và dropout tạo khoảng trống timestamp. Trên eval kỳ vọng bù bias hoặc latency giảm NIS, còn MOTA có thể ít đổi nếu số đo bị bỏ.

`loo_innovations` trong scaffold dựng track từ hai cảm biến và dùng cảm biến còn lại để lấy phần dư cùng độ lệch chuẩn dự đoán. Trong `diagnose`, phần dư chuẩn hóa `nu/sd` tạo thống kê GLR cho hai giả thuyết. Bias tạo phần dư có hướng bền theo thời gian. Latency tạo phần dư có thể giải thích bằng `tau × g`, trong đó `g` đo thay đổi kỳ vọng của phép đo khi lùi timestamp. Riêng range camera có thể dùng mô hình sai lệch theo tỷ lệ. Dropout dựa vào các khoảng trống timestamp trên 1 s. Hàm `innovation_whiteness` kiểm tự tương quan của chuỗi chiếu lên dấu hiệu lỗi và được dùng làm thông tin hỗ trợ khi xếp các giả thuyết có cùng điểm.

Mỗi điểm bắt đầu ứng viên phải còn ít nhất 20 quan sát trải trên tối thiểu 1 s. Thống kê GLR được chuẩn hóa bằng ngưỡng thực nghiệm 40 cho bias và 35 cho latency trước khi so điểm. Latency chỉ được xét với `0,1 < tau < 1 s`. Các giá trị này là tham số của phép chẩn đoán trên mô phỏng.

`estimate_time_offset` quét NIS/dof trung bình trên lưới 0–0,60 s, bước 0,05 s. Nếu cực tiểu nằm trong lưới và ba điểm lân cận tạo parabol lồi, hàm lấy đỉnh trong đoạn đó. Với dropout, scaffold tiếp tục dự báo track trong thời gian coast nếu thiếu số đo. Khi khoảng trống dài, độ bất định tăng hoặc track hết thời gian coast. Gating có thể loại số đo khi đối tượng xuất hiện lại ở quá xa vị trí dự báo.

Trên bốn seed tuning có lỗi công khai, cả bốn chẩn đoán đúng cảm biến và loại lỗi. Sai số thời điểm lần lượt là 0,05 s (radar bias), 1,85 s (camera latency), 0,00 s (LiDAR dropout) và 16,45 s (camera bias). Kết quả camera bias cho thấy chấm đúng loại lỗi vẫn có thể đi kèm sai số onset lớn. Runner chốt `refine_tau=False` vì RMSE vị trí trung bình sau bù là **0,643 m** với ước lượng GLR và **0,651 m** khi dùng bước quét tinh chỉnh. Ở lượt thử tinh chỉnh camera latency trên tuning, hàm quét ước lượng **0,506 s**.

Chẩn đoán được ghi lúc **11:35:15 +07:00**, lưu trong commit `ea96bb6`, rồi nhãn được mở lúc **11:36:17 +07:00** ngày 10/12/2026. Bảng lấy bốn dòng eval trong `C.csv` ở lag 0,10 s và đối chiếu nhãn trong `results.json`. NIS trong bảng là NIS/dof trung bình của mỗi seed. MOTA là tỷ lệ.

| Seed eval | Chẩn đoán / nhãn | Onset báo / thật (s) | Sai lệch (s) | Phương án runner áp dụng | NIS/dof trước → sau | MOTA trước → sau |
|---|---|---:|---:|---|---:|---:|
| `12282336433941199499` | Camera dropout, đúng | 11,35 / 11,53 | 0,18 | Radar bias | 0,982 → 0,988 | 0,791 → 0,773 |
| `9610014421862625858` | Camera dropout, đúng | 11,15 / 11,15 | 0,00 | Coast và cập nhật từ số đo còn lại | 1,005 → 1,005 | 0,858 → 0,858 |
| `8208443270010796281` | Radar bias, đúng | 8,80 / 8,80 | 0,00 | Radar bias | 1,092 → 1,023 | 0,107 → 0,841 |
| `2078472238625073645` | LiDAR bias, đúng | 11,00 / 10,90 | 0,10 | LiDAR bias | 1,025 → 1,015 | 0,620 → 0,690 |

Chẩn đoán đúng **4/4** cặp cảm biến và loại lỗi. Sai số onset lớn nhất **0,18 s** trên eval. NIS giảm ở cả hai seed bias như dự đoán. Radar bias sau bù còn cải thiện RMSE từ 1,215 xuống 0,628 m và MOTA tăng 0,734. Ở LiDAR bias, MOTA tăng dù RMSE tăng từ 0,639 lên 0,772 m. MOTA phản ánh mất track, báo giả và đổi ID, trong khi RMSE đo sai số vị trí của các cặp ghép, nên hai metric có thể đổi khác chiều.

Với seed dropout đầu tiên, chẩn đoán đứng đầu đúng nhưng `run_fixed` thử cả các ứng viên bù bias/latency và chọn một bù radar bias theo điểm fit nội bộ. Sau bù, NIS nhích lên và MOTA giảm 0,018. Seed dropout thứ hai giữ nguyên tracking. Kết quả này cho thấy độ đúng chẩn đoán và hiệu quả bù đo hai bước khác nhau. Eval không có ca latency. Dấu hiệu và ước lượng latency được đối chiếu ở tuning và test.

## Giới hạn và tái lập

1. FusionNight sử dụng mô hình nhiễu radar và kiểu lỗi được quy định trong mô phỏng. Kết quả áp dụng với phân bố nhiễu, tần số, cảnh đêm mưa và dải lỗi mô phỏng của lab. Chuyển sang radar thật cần kiểm tra nhiễu theo tầm, cụm phản xạ và môi trường.
2. Mô phỏng dùng bốn seed tuning và bốn seed eval. Kết luận về xác suất đổi làn và chi phí cảnh báo phụ thuộc vào cấu hình cao tốc, cửa sổ cảnh báo và trọng số bỏ sót của bài.
3. Chẩn đoán dùng một phép so sánh tổng hợp từ các track ghép được và ưu tiên một lỗi chính. Che khuất, nhiều lỗi đồng thời, hoặc bias xuất hiện từ từ có thể làm mờ thời điểm bắt đầu và gây nhầm giữa lỗi thời gian với lỗi đo.

### Tái lập

Từ `src/av/`, với môi trường Python đã cài `requirements.txt`, chạy `python verify.py --mssv 2A202604086 --rerun`. Verifier tự chạy lại A–C và chẩn đoán từ seed cá nhân, rồi so với đầu ra đã lưu. Nhật ký [runs.csv](../../src/av/results/runs.csv) ghi các lần `predict`, thực nghiệm, chẩn đoán và reveal. Khi tái lập bài đã nộp, dùng verifier để giữ nguyên mốc chẩn đoán trong lịch sử.

Verifier đạt **60/60 PASS**, không có `FAIL` hoặc `WARN` về ngưỡng. A, B, C khớp bản chạy lại với dung sai tuyệt đối `0,0001`. Chẩn đoán chạy lại và khớp bản ghi trước reveal.

Chỉ số chấm trên eval dùng trung vị qua bốn seed, với tracking lấy từ C sau bù và FDE 6 s từ mô hình đa mode trong B. Độ đúng chẩn đoán dùng tỷ lệ trên cả bốn seed.

| Chỉ số | Eval | Ngưỡng verifier |
|---|---:|---:|
| RMSE vị trí (m) | 0,660 | ≤ 0,894 |
| MOTA | 0,807 | ≥ 0,677 |
| HOTA | 0,701 | ≥ 0,560 |
| IDF1 | 0,883 | ≥ 0,703 |
| NIS/dof | 1,010 | 0,6–1,6 |
| NIS trong dải | 0,958 | ≥ 0,762 |
| NEES trong dải | 0,712 | ≥ 0,540 |
| FDE 6 s (m) | 1,301 | ≤ 1,775 |
| Độ đúng chẩn đoán | 4/4 | ≥ 0,75 |

`pytest` ghi nhận **30 pass và 1 skip**. Test bị bỏ qua cần `TRACK4_SIM` để đối chiếu HOTA với mã metric nguồn. Cả ba test bonus chạy thành công.

### Bonus mã nguồn

- **Covariance intersection.** `ci_fuse` trộn hai ma trận thông tin và quét trọng số theo trace của hiệp phương sai. Test với `Pa = diag(1, 4)` và `Pb = diag(4, 1)` cho trọng số 0,5 và hiệp phương sai hợp nhất `1.6 × I₂`.
- **Số đo ngoài thứ tự.** `oosm_reprocess` phục hồi snapshot trước vị trí chèn và chạy lại các scan sau đó. Test chèn scan ở 0,15 s vào lịch sử 0,10/0,20/0,30 s và xác nhận kết quả xử lý theo thứ tự 0,10/0,15/0,20/0,30 s.
- **CUSUM.** `cusum` tích lũy phần vượt mức tham chiếu, chặn ở 0 và lưu chỉ số lần đầu vượt ngưỡng. Với 50 mẫu bằng 1 rồi chuyển sang 3, `nu = 1,5` và `h = 4,5`, test xác nhận cảnh báo tại chỉ số 53 (mẫu thứ tư sau thay đổi). Ba bonus được kiểm riêng bằng `pytest`; số liệu A–C đến từ pipeline bắt buộc.
