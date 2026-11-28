# Script thuyết trình: RoboTaxi, đội 48

Tổng thời lượng khoảng 10 phút, 10 slide. Thời gian gợi ý ghi trong ngoặc vuông.

## Slide 1: Dạy yolo26n-seg nhìn đường phố Việt Nam

[~40 giây]
Xin chào ban giám khảo và các bạn. Chúng em là đội 48.

Cuộc thi RoboTaxi lần này là một cuộc thi hướng dữ liệu: mô hình được cố định là yolo26n-seg, ảnh đầu vào 640 pixel, và mọi đội đều dùng cùng một kiến trúc. Vì vậy, thứ duy nhất tạo ra khác biệt là dữ liệu mà mỗi đội đưa vào và cách huấn luyện trên dữ liệu đó.

Mục tiêu của đội em là dạy một mô hình rất nhỏ nhận ra đúng giao thông Việt Nam: nhiều xe máy, người mặc áo mưa, biển báo kiểu Việt Nam.

Trong khoảng 10 phút, em sẽ đi qua bốn phần: bài toán, cách chúng em chọn và xử lý dữ liệu, các vòng huấn luyện, và cuối cùng là kết quả cùng những bài học rút ra. Bài nộp chính của đội đạt 58,66 điểm trên bảng public.

## Slide 2: Cùng một mô hình: khác biệt nằm ở dữ liệu

[~60 giây]
Trước hết là bài toán. Ban tổ chức cố định mô hình yolo26n-seg, là phiên bản nhỏ nhất, chỉ khoảng 2,7 triệu tham số, với ảnh đầu vào 640 pixel. Mô hình phải phân đoạn instance cho 11 lớp: ô tô, xe buýt, xe tải, xe khác, xe máy và xe đạp tách riêng trường hợp có người lái và không có người lái, người đi bộ, biển báo và đèn giao thông.

Điểm được tính bằng 100 nhân mask mAP từ IoU 0,5 đến 0,95, tức là mask phải khớp rất sát mới được điểm cao.

Hai ràng buộc thực tế của đội em: thứ nhất là phần cứng, chỉ có một laptop RTX 3050 với 4 GB VRAM; thứ hai là thời gian, khoảng một ngày từ lúc có dữ liệu thô đến lúc nộp bài.

Vì mô hình nhỏ và thời gian ngắn, câu hỏi trung tâm của đội em là: đưa dữ liệu gì vào để mỗi giờ GPU mang lại nhiều điểm nhất.

## Slide 3: Giải pháp trong một hình

[~60 giây]
Trước khi đi vào chi tiết, đây là toàn bộ giải pháp của đội em trong một hình, gồm năm bước.

Bước một, thu thập: hai bộ ảnh công khai, một bộ ảnh đường phố khắp thế giới và một bộ ảnh đường phố Việt Nam.
Bước hai, chuẩn hóa nhãn: bộ ảnh thế giới có tới 124 loại nhãn, chúng em đổi về đúng 11 lớp mà cuộc thi yêu cầu.
Bước ba, tự gán nhãn: bộ ảnh Việt Nam gần như chưa có nhãn, nên chúng em dùng các mô hình AI lớn để tự khoanh và tô viền xe, người.
Bước bốn, chọn lọc: giữ lại ảnh khó và ảnh Việt Nam, bỏ bớt ảnh thừa, để máy học nhanh hơn.
Bước năm, huấn luyện 40 vòng và luôn chấm thử trước khi nộp.

Cách dễ hình dung nhất: việc này giống dạy một tài xế mới. Mình cho họ xem đúng đường phố họ sẽ chạy, chỉ rõ những chỗ họ hay nhầm, và cho họ tập nhiều vòng hơn, thay vì bắt họ xem đi xem lại những cảnh giống hệt nhau. Các slide tiếp theo đi lần lượt từng bước.

## Slide 4: Hai nguồn công khai bù trừ cho nhau

[~60 giây]
Bước đầu tiên là chọn nguồn dữ liệu. Đội em dùng hai bộ dữ liệu công khai, và chúng bù trừ cho nhau.

Bộ thứ nhất là Mapillary Vistas phiên bản 2.0, gồm 20.000 ảnh đường phố trên toàn thế giới. Điểm mạnh là mask instance do người gán, rất chính xác, và có đủ cả 11 lớp của cuộc thi. Điểm yếu là rất ít xe máy và không có bối cảnh giao thông Việt Nam.

Bộ thứ hai là Traffic-sign-detection-VietNam trên Hugging Face, khoảng 3.400 ảnh chụp đường phố Việt Nam. Đây đúng là bối cảnh mà RoboTaxi sẽ gặp: xe máy dày đặc, người mặc áo mưa, biển báo kiểu Việt Nam. Nhưng bộ này chỉ có hộp bao cho biển báo, không có mask, và hoàn toàn không gán xe hay người. Nên đội em phải tự tạo nhãn cho nó, em sẽ nói ở slide 6.

Cả hai bộ đều tải công khai: Mapillary Vistas từ trang mapillary.com/dataset/vistas, bộ ảnh Việt Nam từ Hugging Face, đường dẫn ghi ngay dưới mỗi thẻ. Cả hai đều dùng theo giấy phép nghiên cứu, phi thương mại.

## Slide 5: Áp đúng hướng dẫn gán nhãn của cuộc thi

[~70 giây]
Bước hai: Mapillary có 124 lớp, nên đội em viết script chuyển về đúng 11 lớp của cuộc thi, và bám sát tài liệu hướng dẫn gán nhãn.

Có bốn quy tắc quan trọng.
Một: người lái và chiếc xe họ đang lái được gộp thành một mask duy nhất, Motorcyclist hoặc Cyclist. Chúng em nới rộng mask người lái một chút rồi gán vào chiếc xe tiếp xúc nhiều pixel nhất. Xe không có người lái thì giữ là Motorcycle hoặc Bicycle.
Hai: bỏ những vật quá nhỏ, có cạnh ngắn dưới 1,25% cạnh dài của ảnh, đúng ngưỡng trong hướng dẫn.
Ba: một chiếc xe bị cột điện che thành hai mảnh vẫn phải là một instance, nên chúng em nối các mảnh lại.
Bốn: các vùng đám đông không tách được từng đối tượng thì tô xám, để mô hình không bị dạy rằng đó là nền.

Kết quả là khoảng 230 nghìn mask, không có lỗi nào. Nhưng dữ liệu lệch lớp rất mạnh: ô tô có hơn 100 nghìn mask, trong khi Other vehicle chưa tới 2 nghìn. Điều này ảnh hưởng trực tiếp đến cách chúng em cắt gọn dữ liệu ở bước sau.

## Slide 6: Dùng AI lớn để gán nhãn cho AI nhỏ

[~80 giây]
Bước ba là phần đội em đầu tư nhiều nhất: tự tạo nhãn cho ảnh Việt Nam, vì bộ này chỉ có hộp biển báo.

Quy trình có năm bước.
Một: dùng một mô hình lớn là YOLO11x-seg huấn luyện trên COCO để phát hiện ô tô, xe buýt, xe tải, xe máy, xe đạp, người và đèn giao thông. Mỗi lớp có một ngưỡng tin cậy riêng; ví dụ xe hai bánh dùng ngưỡng thấp hơn vì hay bị che khuất.
Hai: biển báo thì giữ nguyên hộp bao gốc do người gán, vì đó là nhãn đáng tin nhất.
Ba: tất cả hộp bao được đưa vào SAM 2.1 để sinh mask chính xác theo đường viền.
Bốn: gộp người lái với xe theo đúng quy tắc cuộc thi. Khi duyệt bằng mắt, chúng em phát hiện người mặc áo mưa trùm kín xe máy bị gán nhầm thành người đi bộ, nên đã thêm một luật riêng cho trường hợp này.
Năm: loại các khung hình gần trùng nhau bằng dhash, và kiểm tra mẫu bằng mắt.

Kết quả là gần 2.800 ảnh train và 339 ảnh val. Dù đã thêm ảnh Việt Nam, tập train vẫn lệch rất mạnh: lớp nhiều mẫu nhất là biển báo với 153.908 mẫu, lớp ít nhất là phương tiện khác chỉ 1.393 mẫu. Slide tiếp theo sẽ nói rõ hơn về sự lệch này.

Cần nhấn mạnh: YOLO11x và SAM2 chỉ dùng để tạo nhãn. Bài nộp chỉ là yolo26n-seg đúng quy định.

## Slide 7: 4 lớp chiếm gần hết dữ liệu

[~60 giây]
Trước khi nói về cách chọn lọc dữ liệu, em muốn chỉ ra vấn đề lớn nhất của dữ liệu: lệch lớp.

Biểu đồ này là số mẫu của từng lớp trong tập train. Bốn lớp đầu là biển báo, ô tô, đèn giao thông và người đi bộ: mỗi lớp có từ 50 nghìn đến hơn 150 nghìn mẫu. Bảy lớp còn lại, gồm xe tải, xe buýt, xe máy, xe đạp và phương tiện khác, đều dưới 7 nghìn mẫu. Lớp ít nhất là phương tiện khác, chỉ 1.393 mẫu, ít hơn biển báo khoảng 110 lần.

Vấn đề là cách chấm điểm: mỗi lớp chiếm một phần mười một tổng điểm như nhau. Nếu cứ để nguyên, mô hình sẽ học rất kỹ ô tô và biển báo, nhưng gần như bỏ qua các lớp hiếm, và điểm trung bình bị kéo xuống.

Thêm một khó khăn nữa: hơn 105 nghìn biển báo nhỏ hơn 64 pixel. Vật càng nhỏ thì tô viền càng khó khớp.

Cách đội em xử lý: giữ toàn bộ ảnh có lớp hiếm, bỏ bớt ảnh chỉ có ô tô, biển báo và đèn, và lặp ảnh Việt Nam ba lần, vì ảnh Việt Nam có rất nhiều xe máy. Slide tiếp theo là chi tiết của bước chọn lọc này.

## Slide 8: Ít ảnh hơn, nhiều epoch hơn

[~70 giây]
Bước bốn là quyết định quan trọng nhất về dữ liệu.

Lần chạy đầu tiên, đội em đưa toàn bộ dữ liệu vào với ảnh 1280 pixel. Mỗi epoch mất khoảng 25 phút và máy hết RAM. Với thời gian còn lại, chúng em chỉ chạy được khoảng 20 epoch, quá ít cho một mô hình train từ đầu.

Vì vậy chúng em cắt gọn có chủ đích. Toàn bộ ảnh Mapillary có lớp hiếm hoặc khó, như xe buýt, xe tải, xe hai bánh, người, đều được giữ lại: hơn 11 nghìn ảnh. Giữ thêm 434 ảnh không có đối tượng để mô hình học nền và bớt báo nhầm. Riêng ảnh chỉ có ô tô, biển báo và đèn, những lớp vốn đã thừa mẫu, thì chỉ lấy ngẫu nhiên 1.500 ảnh và bỏ gần 5 nghìn ảnh. Với ảnh Việt Nam, bỏ các ảnh chỉ có biển báo cận cảnh, và lặp phần còn lại ba lần khi huấn luyện để mô hình thích nghi với giao thông Việt Nam.

Tổng cộng còn khoảng 15 nghìn ảnh, thu về 640 pixel. Mỗi epoch giảm từ 25 xuống 15 phút, và cùng 9,5 giờ GPU chúng em chạy được 40 epoch thay vì 20.

## Slide 9: Học càng nhiều vòng, điểm càng cao

[~100 giây]
Bước năm là huấn luyện và kết quả.

Vòng huấn luyện chính chạy 9,5 giờ trên laptop, được 40 vòng học, mà người làm AI gọi là 40 epoch. Biểu đồ bên trái cho thấy điểm tự chấm trên 339 ảnh Việt Nam: sau 6 vòng được 36 điểm, sau 17 vòng được 42,5, và sau 40 vòng được 47,5. Điểm vẫn tăng đều, nên quyết định chọn lọc dữ liệu để chạy được nhiều vòng hơn là đúng hướng.

Sau đó chúng em thử fine-tune, tức là cho mô hình đã train xong học thêm một chút với tốc độ học thấp. Lần một: learning rate 0,002, tắt mosaic để mô hình nhìn ảnh thật, lặp ảnh có lớp hiếm ba lần và ảnh Việt Nam hai lần, chạy 0,9 giờ. Kết quả 46,8 điểm, thấp hơn bản final một chút; trên ảnh Mapillary cũng thấp hơn, 25,3 so với 26,3. Lần hai giảm learning rate xuống 0,001 và chạy thêm 0,2 giờ, nhưng không kịp chấm trước hạn nộp.

Chúng em cũng thử ghép nhiều bản mô hình bằng cách lấy trung bình trọng số: được 47,5, ngang bằng final. Vì không có cách nào vượt rõ ràng, đội em giữ bản 40 vòng làm bài nộp.

Trên bảng public, bài nộp đạt 58,66 điểm. Bảng public dùng một thang điểm khác nên không so trực tiếp với biểu đồ.

Nhìn theo từng lớp, mô hình nhận tốt nhất biển báo, xe tải và xe buýt, khoảng 70 điểm. Yếu nhất là xe hai bánh không có người lái và người đi bộ, khoảng 30 đến 35 điểm, vì đây là những vật nhỏ và hay bị che khuất.

## Slide 10: Bốn điều đội 48 rút ra

[~70 giây]
Từ quá trình này, đội em rút ra bốn bài học.

Thứ nhất, dữ liệu đúng bối cảnh quan trọng hơn số lượng. Bỏ gần 5 nghìn ảnh chỉ có ô tô và biển báo không làm mô hình kém đi, mà còn cho phép train gấp đôi số epoch, và điểm tăng từ 42,5 lên 47,5.

Thứ hai, nhãn nháp tự động bằng YOLO11x và SAM2 đủ tốt để đưa giao thông Việt Nam vào tập train, nhưng nó sai có hệ thống, ví dụ người mặc áo mưa hay xe máy đang đỗ. Phải có người duyệt bằng mắt.

Thứ ba, tập val tự làm chỉ nên dùng để so sánh tương đối giữa các bản. Điểm thật trên bộ test thấp hơn, vì nhãn nháp của chúng em khác cách gán nhãn của ban tổ chức.

Thứ tư, và là bài học ngay sáng nay: luôn chấm thử trước khi nộp. Một checkpoint tải về từ cloud sát giờ nộp hóa ra chỉ là epoch 0, được 13,6 điểm. Nhờ chấm thử bằng bộ chấm chính thức mà đội không nộp nhầm.

## Slide 11: Ba việc đội sẽ làm nếu có thêm thời gian

[~50 giây]
Cuối cùng là hướng tiếp theo. Nếu có thêm thời gian, đội em sẽ làm ba việc.

Một: sửa nhãn Việt Nam bằng tay. Chúng em đã chuẩn bị sẵn gói CVAT gồm 150 ảnh val và 150 ảnh train có khả năng sai nhiều nhất. Sửa val giúp điểm tự chấm đáng tin hơn, còn sửa train giúp mô hình học đúng hơn.

Hai: bổ sung mẫu cho các lớp yếu như xe đạp, xe hai bánh không người lái, người đi bộ và Other vehicle. Mỗi lớp chiếm một phần mười một tổng điểm, nên nâng lớp yếu là cách tăng điểm hiệu quả nhất.

Ba: train lâu hơn. Điểm vẫn đang tăng ở epoch 40, nên với GPU lớn hơn, chúng em có thể dùng toàn bộ dữ liệu và chạy nhiều epoch hơn.

Phần trình bày của đội 48 đến đây là hết. Em cảm ơn ban giám khảo đã lắng nghe, và rất mong nhận được câu hỏi cũng như góp ý.
