# Kiểm tra proposal mới

Proposal mạch lạc và làm được. Các số ở ví dụ 4.4 đúng (0,61 và 0,99 bit). Có ba điểm nên sửa trước khi nộp
vì chúng làm hỏng kết luận hoặc không chạy được như đã viết, và một số điểm nên ghi rõ hơn.

## Nên sửa trước khi nộp

### 1. H2 gần như không thể được xác nhận với thiết kế hiện tại
Proposal cho tối đa hai lượt hỏi và không hỏi lại thuộc tính đã hỏi. Giả sử có hai ứng viên khác nhau ở cả hai thuộc tính, niềm tin bằng nhau,
câu trả lời đầu sai và câu thứ hai đúng:

- trọng số của đích thật là ε·(1−ε);
- trọng số của đích sai là (1−ε)·ε.

Hai bên hòa ở 0,5. Vậy Bayes chỉ biến "chọn sai" thành "chưa giải quyết", không đưa được về đích đúng. Kết quả
chạy cũng vậy: trong các hội thoại có câu trả lời sai, C và D đều có độ chính xác bằng 0.

**Đề xuất (chọn một):**
- Viết lại H2: *"Cập nhật Bayesian có mô hình nhiễu làm giảm tỷ lệ chọn sai đích khi câu trả lời có nhiễu, so với
  lọc cứng, đổi lại tỷ lệ chưa giải quyết có thể tăng."* Cách này không cần đổi thí nghiệm, nhưng kết quả hiện tại
  cho thấy mức giảm rất nhỏ ở ngưỡng τ đã chọn.
- Hoặc thêm câu xác nhận ("Bạn muốn đến phòng họp A phải không?") và cho phép ba lượt. Cách này cho Bayes cơ hội
  sửa sai thật, nhưng phải chỉnh lại tham số trên dev và cần tập test mới, vì tập test hiện tại đã được xem.

### 2. "Nhiệt độ bằng 0" và "sinh lại" mâu thuẫn nhau (4.1)
Ở nhiệt độ 0, gửi lại cùng một yêu cầu sẽ cho gần như cùng một đầu ra sai. Ngoài ra Claude API hiện từ chối tham số
`temperature` (lỗi 400), nên câu này không áp dụng được nếu dùng Claude.

**Câu thay thế:** *"Đầu ra sai bị loại và sinh lại tối đa hai lần, mỗi lần kèm đầu ra trước và danh sách lỗi. Mọi phản
hồi được lưu lại (cache) cùng tên mô hình và prompt để thí nghiệm lặp lại được; nhiệt độ đặt bằng 0 nếu API hỗ trợ."*

### 3. Mức nhiễu lấy từ khảo sát không khớp lịch (5.1 và mục 7)
Khảo sát chạy ở tuần 4, còn thí nghiệm offline cần mức nhiễu từ tuần 2–3. Chọn mức nhiễu sau khi đã thấy kết quả
cũng làm yếu phần đánh giá.

**Câu thay thế:** *"Các mức nhiễu 0; 0,1; 0,2 được chốt trước. Tỷ lệ trả lời sai và 'không biết' của người thật được
dùng để chạy thêm một điều kiện đối chiếu."*

## Nên ghi rõ hơn

| Mục | Vấn đề | Cách tôi đã làm trong code |
|---|---|---|
| 5, H1 | Không nói B làm gì khi thuộc tính kế tiếp không phân biệt được ứng viên | B bỏ qua thuộc tính đó. B vì thế mạnh hơn, và IG có ít chỗ để hơn |
| 5, H1 | Với 3 thuộc tính và 2–4 ứng viên, IG và thứ tự cố định thường hỏi giống nhau | Bản đồ được thiết kế để mỗi nhóm phòng có thuộc tính tốt nhất khác nhau; điều này được ghi là giới hạn |
| 4.1 | Điểm TF-IDF và điểm LLM khác thang đo | Mỗi nguồn có T và ngưỡng khớp riêng; τ, δ, ε dùng chung |
| 4.2, 4.3 | "Yêu cầu chọn đích hoặc ghi nhận chưa giải quyết" là hai kết quả khác nhau | Luôn ghi "chưa giải quyết" |
| 5, F | LLM tự viết câu hỏi thì người dùng mô phỏng trả lời thế nào? | Câu hỏi phải nêu thuộc tính và các giá trị có trên bản đồ; lời văn tự do |
| 5, F | Nếu F hỏi thẳng tên phòng và người dùng luôn biết tên, F thắng dễ | Mặc định người dùng không biết tên chính thức; biến thể `F-names` cho trường hợp biết |
| 5 | Ca "không khớp" nếu được lọc bằng TF-IDF sẽ thiên vị C so với E | Kiểm tra ca chỉ dựa vào bản đồ và nhãn |
| 6 | Candidate recall không định nghĩa được cho F | Để trống ở F |
| 5.1 | Người dùng gõ lệnh, nhưng cây quyết định đã tính sẵn cho một lệnh cố định | Trang chỉ kiểm tra lệnh có nêu loại phòng, rồi dùng cây của loại phòng đó; câu gõ được lưu |
| 5.1 | 15–20 người không chia đều cho 4 nhóm Latin square | Nên tuyển 16 hoặc 20; liên kết `?p=1`, `?p=2`… tự chia đều |
| 5.1 | B và C dùng cùng mẫu câu, nên câu Likert "mức tự nhiên" khó khác nhau | Nên chọn trước "mức phiền" làm chỉ số chính của H3, các chỉ số khác là phụ |

## Tài liệu tham khảo
- [1] CLARA: thêm tập 9, số 2, trang 1059–1066.
- [2] Ask-to-Act: đã cập nhật đầy đủ tác giả (E. A. Ogbadu, S. Lukin, C. Matuszek), hội nghị RO-MAN 2026,
  trang 2476–2482 và DOI trong `report/chapters/references.bib` (không nhầm với arXiv:2504.00907).
- [7] Đã xuất bản ở IEEE RO-MAN 2025, trang 649–656; nên trích bản này thay cho arXiv.
- [11] Đúng: 16 người tham gia.
- [12] OSDAG: mã arXiv và tên bài khớp; danh sách tác giả tôi chưa xác nhận được.
- [3]–[6], [8]–[10]: chưa tra lại từng mục, thông tin khớp với hiểu biết chung về các bài này.

## Đối chiếu proposal với code

| Proposal | Trạng thái |
|---|---|
| Bản đồ một tầng, TF-IDF và bí danh, softmax, hiệu chỉnh T, ECE | Xong |
| IG, cập nhật Bayes, dưới ngưỡng thì "chưa giải quyết" | Xong |
| A, B (6 thứ tự), C, D: 45 ca, 3 mức nhiễu, 20 seed, quét ngưỡng, bootstrap, McNemar | Xong, có kết quả |
| LLM có schema, kiểm tra đầu ra, sinh lại, cache, quay về TF-IDF | Xong, chạy với Gemini (`gemini-3.5-flash-lite`) trên dev và test |
| E, F và hai ablation (bỏ kiểm tra, bỏ danh sách địa điểm) | Xong, có kết quả |
| LLM hiểu câu trả lời gõ tự do (demo, ROS node) | Xong; đã chạy với Gemini thật trong quy trình bản đồ tự quét (`results/field/`) |
| Nav2 trên bộ mô phỏng: 3 pose baseline, 10 ca | Xong trên cả bản đồ có sẵn (`results/sim/`) và quy trình tự quét SLAM + AMCL (`results/field/`) |
| Trang khảo sát, phân tích Wilcoxon | Xong; **chưa có người tham gia** |
| TurtleBot4 thật | **Chưa chạy**; xem `REAL_ROBOT_TODO.md` |
