# C0 sample — 50 L5 seed items (train)

## spider-train-01515 (insurance_and_eClaims)

- SQL: `SELECT policy_type_code FROM policies GROUP BY policy_type_code HAVING count(*)  >  2`
- EN: Which types of policy are chosen by more than 2 customers? Give me the policy type codes.
- es (MultiSpider): ¿Qué tipo de póliza es elegida por más de 2 clientes?Dame el Código del tipo de póliza.
- tr (TURSpider): 2'den fazla müşteri tarafınndan seçilen poliçe türleri nelerdir? Poliçe türü kodlarını ver.
- tr SQL: `SELECT poliçe_türü_kodu FROM poliçeler GROUP BY poliçe_türü_kodu HAVING count(*) > 2`
- vi (ours): Loại chính sách nào được chọn bởi nhiều hơn 2 khách hàng? Hãy cho tôi mã loại chính sách.
- vi (MultiSpider): Những loại chính sách nào được lựa chọn bởi nhiều hơn 2 khách hàng ? Cho biết mã của những loại chính sách đó .

## spider-train-00287 (twitter_1)

- SQL: `SELECT T1.name ,  T1.email FROM user_profiles AS T1 JOIN follows AS T2 ON T1.uid  =  T2.f1 GROUP BY T2.f1 HAVING count(*)  >  1`
- EN: Find the name and email for the users who have more than one follower.
- es (MultiSpider): Busque el nombre y el correo electrónico de los usuarios que tienen más de un seguidor.
- tr (TURSpider): Birden fazla takipçisi olan kullanıcıların isimlerini ve eposta adreslerini bul.
- tr SQL: `SELECT T1.isim , T1.eposta FROM kullanıcı_profilleri AS T1 JOIN takipler AS T2 ON T1.kullanıcı_no = T2.t1 GROUP BY T2.t1 HAVING count(*) > 1`
- vi (ours): Tìm tên và email của những người dùng có hơn một người theo dõi.
- vi (MultiSpider): Tìm tên và email của những người dùng có nhiều hơn một người theo dõi .

## spider-train-03401 (manufacturer)

- SQL: `SELECT t1.manufacturer_id ,  t1.num_of_shops FROM manufacturer AS t1 JOIN furniture_manufacte AS t2 ON t1.manufacturer_id  =  t2.manufacturer_id ORDER BY t2.Price_in_Dollar DESC LIMIT 1`
- EN: Find the id and number of shops for the company that produces the most expensive furniture.
- es (MultiSpider): Encuentre la identificación y el número de tiendas de la empresa que produce los muebles más caros.
- tr (TURSpider): En pahalı mobilyayı üreten firmanın numarasını ve mağaza sayısını bul.
- tr SQL: `SELECT t1.üretici_no , t1.Mağaza_Sayısı FROM üretici AS t1 JOIN mobilya_imalatı AS t2 ON t1.üretici_no = t2.Üretici_no ORDER BY t2.Dolar_Bazında_Fiyat DESC LIMIT 1`
- vi (ours): Tìm mã số (ID) và số lượng cửa hàng của công ty sản xuất loại nội thất đắt nhất.
- vi (MultiSpider): Tìm id và số lượng các cửa hàng của nhà sản xuất đã làm ra các loại đồ nội thất đắt tiền nhất .

## spider-train-02867 (icfp_1)

- SQL: `SELECT t3.title FROM authors AS t1 JOIN authorship AS t2 ON t1.authid  =  t2.authid JOIN papers AS t3 ON t2.paperid  =  t3.paperid WHERE  t1.fname  =  "Aaron" AND t1.lname  =  "Turon"`
- EN: Find all the papers published by "Aaron Turon".
- es (MultiSpider): Encuentre todos los artículos publicados por "Aaron" "Turon".
- tr (TURSpider): Aaron Turon tarafından yayınlanan bütün raporları bul.
- tr SQL: `SELECT t3.başlık FROM yazarlar AS t1 JOIN yazarlık AS t2 ON t1.yazar_no = t2.yazar_no JOIN raporlar AS t3 ON t2.rapor_no = t3.rapor_no WHERE t1.isim = "Aaron" AND t1.soyisim = "Turon"`
- vi (ours): Tìm tất cả bài báo được xuất bản bởi "Aaron Turon".
- vi (MultiSpider): Các bài báo được xuất bản bởi ' Aaron Turon ' có tiêu đề là gì ?

## spider-train-02670 (party_host)

- SQL: `SELECT avg(Number_of_hosts) FROM party`
- EN: Compute the average number of hosts for parties.
- es (MultiSpider): Calcule el número medio de presentadores para fiestas.
- tr (TURSpider): Partiler için ortalama host sayısını hesapla.
- tr SQL: `SELECT avg(Host_sayısı) FROM parti`
- vi (ours): Tính số chủ nhà trung bình cho các bữa tiệc.
- vi (MultiSpider): Trung bình mỗi bữa tiệc được tổ chức bởi bao nhiêu người ?

## spider-train-01829 (browser_web)

- SQL: `SELECT id ,  name ,  market_share FROM browser`
- EN: List the ids, names and market shares of all browsers.
- es (MultiSpider): Enumere las identificaciones, nombres y cuotas de mercado de todos los navegadores.
- tr (TURSpider): Bütün tarayıcıların kimliklerini, isimlerini ve piyasa paylarını listele.
- tr SQL: `SELECT tarayıcı_no , isim , piyasa_payı FROM tarayıcı`
- vi (ours): Liệt kê các id, tên và thị phần của tất cả các trình duyệt.
- vi (MultiSpider): Liệt kê id , tên và thị phần của tất cả các trình duyệt .

## spider-train-01323 (college_2)

- SQL: `SELECT DISTINCT building FROM classroom WHERE capacity  >  50`
- EN: Find the buildings which have rooms with capacity more than 50.
- es (MultiSpider): Encuentra los edificios que tienen habitaciones con capacidad para más de 50.
- tr (TURSpider): Kapasitesi 50'den fazla olan binaları bulun.
- tr SQL: `SELECT DISTINCT bina FROM sınıf WHERE kapasite > 50`
- vi (ours): Tìm các tòa nhà mà có các phòng có sức chứa lớn hơn 50.
- vi (MultiSpider): Tìm các toà nhà có các phòng học với sức chứa hơn 50 .

## spider-train-01186 (election_representative)

- SQL: `SELECT T2.Lifespan FROM election AS T1 JOIN representative AS T2 ON T1.Representative_ID  =  T2.Representative_ID ORDER BY Vote_Percent DESC`
- EN: What are the lifespans of representatives in descending order of vote percent?
- es (MultiSpider): ¿Cuál es la esperanza de vida de los representantes en orden descendente de porcentaje de votos?
- tr (TURSpider): Azalan oy yüzdesi sırasına göre temsilcilerin ömürleri nelerdir?
- tr SQL: `SELECT T2.ömür FROM seçim AS T1 JOIN temsilci AS T2 ON T1.temsilci_no = T2.temsilci_no ORDER BY oy_yüzdesi DESC`
- vi (ours): Tuổi thọ của các đại biểu, sắp xếp theo thứ tự giảm dần của phần trăm phiếu bầu.
- vi (MultiSpider): Liệt kê tuổi thọ của tất cả những người đại diện theo thứ tự tỷ lệ phiếu bầu giảm dần .

## spider-train-05667 (customers_and_products_contacts)

- SQL: `SELECT  T1.customer_name ,  T1.customer_phone FROM customers AS T1 JOIN customer_orders AS T2 ON T1.customer_id  =  T2.customer_id JOIN order_items AS T3 ON T3.order_id  =  T2.order_id GROUP BY T1.customer_id ORDER BY sum(T3.order_quantity) DESC LIMIT 1`
- EN: What are the name and phone of the customer with the most ordered product quantity?
- es (MultiSpider): ¿Cuál es el nombre y el teléfono del cliente con la mayor cantidad de productos pedidos?
- tr (TURSpider): En çok sipariş alan ürün adedi olan müşterinin ismi ve telefonu nedir?
- tr SQL: `SELECT T1.müşteri_ismi , T1.müşteri_telefon_numarası FROM müşteriler AS T1 JOIN müşteri_siparişleri AS T2 ON T1.müşteri_no = T2.müşteri_no JOIN sipariş_eşyaları AS T3 ON T3.sipariş_no = T2.sipariş_no GROUP BY T1.müşteri_no ORDER BY sum(T3.sipariş_miktarı) DESC LIMIT 1`
- vi (ours): Tên và số điện thoại của khách hàng có số lượng sản phẩm đặt hàng nhiều nhất.
- vi (MultiSpider): Tên và số điện thoại của khách hàng có số lượng sản phẩm đặt hàng nhiều nhất ?

## spider-train-00354 (flight_1)

- SQL: `SELECT min(distance) ,  avg(distance) ,  max(distance) FROM Aircraft`
- EN: What is the minimum, average, and maximum distance of all aircrafts.
- es (MultiSpider): ¿Cuál es la distancia mínima, media y máxima de todos los aviones?
- tr (TURSpider): Tüm uçakların minimum, ortalama ve maksimum mesafesi nedir?
- tr SQL: `SELECT min(uzaklık) , avg(uzaklık) , max(uzaklık) FROM uçak`
- vi (ours): Khoảng cách tối thiểu, trung bình và tối đa của tất cả các máy bay là bao nhiêu?
- vi (MultiSpider): Quãng đường bay ngắn nhất , trung bình và dài nhất của tất cả các máy bay là bao nhiêu ?

## spider-train-00346 (flight_1)

- SQL: `SELECT name ,  distance FROM Aircraft`
- EN: Show name and distance for all aircrafts.
- es (MultiSpider): Muestre el nombre y la distancia de todos los aviones.
- tr (TURSpider): Bütün uçakların isimlerini ve uzaklıklarını göster.
- tr SQL: `SELECT isim , uzaklık FROM uçak`
- vi (ours): Hiển thị tên và khoảng cách cho tất cả các máy bay.
- vi (MultiSpider): Hiển thị tên và quãng đường bay của tất cả các máy bay .

## spider-train-01283 (game_injury)

- SQL: `SELECT T1.id ,  T1.name FROM stadium AS T1 JOIN game AS T2 ON T1.id  =  T2.stadium_id JOIN injury_accident AS T3 ON T2.id  =  T3.game_id GROUP BY T1.id ORDER BY count(*) DESC LIMIT 1`
- EN: What are the id and name of the stadium where the most injury accidents happened?
- es (MultiSpider): ¿Cuál es la identificación y el nombre del estadio donde ocurrieron la mayoría de los accidentes con lesiones?
- tr (TURSpider): En çok sakatlığın olduğu stadyumun kimliği ve ismi nedir?
- tr SQL: `SELECT T1.stadyum_no , T1.isim FROM stadyum AS T1 JOIN maç AS T2 ON T1.stadyum_no = T2.stadyum_no JOIN sakatlık AS T3 ON T2.maç_no = T3.maç_no GROUP BY T1.stadyum_no ORDER BY count(*) DESC LIMIT 1`
- vi (ours): id và tên của sân vận động nơi xảy ra nhiều tai nạn chấn thương nhất là gì?
- vi (MultiSpider): Sân vận động nào đã xảy ra nhiều tai nạn thương tích nhất ? Cho biết id và tên của sân vận động này .

## spider-train-02651 (local_govt_mdm)

- SQL: `SELECT T1.source_system_code ,  T1.master_customer_id ,  T2.council_tax_id FROM CMI_Cross_References AS T1 JOIN Parking_Fines AS T2 ON T1.cmi_cross_ref_id  =  T2.cmi_cross_ref_id`
- EN: Wat is the tax source system code and master customer id of the taxes related to each parking fine id?
- es (MultiSpider): ¿Cuál es el código del sistema de fuente de impuestos y la identificación de cliente maestro de los impuestos relacionados con cada identificación de multa de estacionamiento?
- tr (TURSpider): Her park cezasıyla alakalı vergilerin kaynak sistem kodları ve efendi müşteri kimlikleri nelerdir?
- tr SQL: `SELECT T1.kaynak_sistem_kodu , T1.efendi_müşteri_no , T2.meclis_vergi_no FROM CMI_Cross_Referansları AS T1 JOIN Park_Cezaları AS T2 ON T1.cmi_cross_ref_no = T2.cmi_cross_ref_no`
- vi (ours): Mã hệ thống nguồn thuế và mã khách hàng chính của các khoản thuế liên quan đến từng mã phạt đỗ xe là gì?
- vi (MultiSpider): Cho biết mã hệ thống nguồn thuế và id khách hàng chính của các loại thuế liên quan đến từng vụ xử phạt đậu xe .

## spider-train-02805 (news_report)

- SQL: `SELECT Nationality ,  Age FROM journalist`
- EN: What are the nationalities and ages of journalists?
- es (MultiSpider): ¿Cuáles son las nacionalidades y edades de los periodistas?
- tr (TURSpider): Gazetecilerin milliyetleri ve yaşları nelerdir?
- tr SQL: `SELECT Milliyet , Yaş FROM Gazeteci`
- vi (ours): Liệt kê quốc tịch và độ tuổi của các nhà báo.
- vi (MultiSpider): Cho biết quốc tịch và độ tuổi của các nhà báo .

## spider-train-06955 (architecture)

- SQL: `SELECT T1.id ,  T1.name ,  T1.nationality FROM architect AS T1 JOIN mill AS T2 ON T1.id  =  T2.architect_id GROUP BY T1.id ORDER BY count(*) DESC LIMIT 1`
- EN: What is the id, name and nationality of the architect who built most mills?
- es (MultiSpider): ¿Cuál es la identificación, el nombre y la nacionalidad del arquitecto que construyó la mayoría de los molinos?
- tr (TURSpider): En çok değirmeni inşa etmiş mimarın numarası, ismi ve milliyeti nedir?
- tr SQL: `SELECT T1.no , T1.isim , T1.milliyet FROM mimar AS T1 JOIN değirmen AS T2 ON T1.no = T2.mimar_no GROUP BY T1.no ORDER BY count(*) DESC LIMIT 1`
- vi (ours): Id, tên và quốc tịch của kiến trúc sư đã xây dựng nhiều cối xoay gió nhất.
- vi (MultiSpider): Cho biết id , tên và quốc tịch của kiến trúc sư đã xây dựng nhiều nhà máy nhất .

## spider-train-00305 (product_catalog)

- SQL: `SELECT attribute_data_type FROM Attribute_Definitions GROUP BY attribute_data_type HAVING count(*)  >  3`
- EN: What are the attribute data types with more than 3 attribute definitions?
- es (MultiSpider): ¿Cuáles son los tipos de datos de atributos con más de 3 definiciones de atributos?
- tr (TURSpider): 3'ten fazla nitelik tanımı olan nitelik veri türleri nelerdir?
- tr SQL: `SELECT nitelik_veri_türü FROM nitelik_tanımları GROUP BY nitelik_veri_türü HAVING count(*) > 3`
- vi (ours): Những kiểu dữ liệu thuộc tính nào có nhiều hơn 3 định nghĩa thuộc tính?
- vi (MultiSpider): Những kiểu dữ liệu thuộc tính nào có trong hơn 3 định nghĩa thuộc tính ?

## spider-train-02317 (perpetrator)

- SQL: `SELECT Country ,  COUNT(*) FROM perpetrator GROUP BY Country ORDER BY COUNT(*) DESC LIMIT 1`
- EN: What is the country that has the most perpetrators?
- es (MultiSpider): ¿Cuál es el país que tiene más perpetradores?
- tr (TURSpider): En çok suçlusu olan ülke nedir?
- tr SQL: `SELECT ülke , COUNT(*) FROM suçlu GROUP BY ülke ORDER BY COUNT(*) DESC LIMIT 1`
- vi (ours): Quốc gia có số lượng kẻ phạm tội nhiều nhất.
- vi (MultiSpider): Quốc gia nào có nhiều tội phạm nhất ?

## spider-train-05657 (customers_and_products_contacts)

- SQL: `SELECT customer_name ,  customer_phone FROM customers WHERE customer_id NOT IN (SELECT customer_id FROM customer_address_history)`
- EN: Show names and phones of customers who do not have address information.
- es (MultiSpider): Muestre los nombres y teléfonos de los clientes que no tienen información de dirección.
- tr (TURSpider): Adres bilgisi olmayan müşterilerin isimlerini ve telefon numaralarını göster.
- tr SQL: `SELECT müşteri_ismi , müşteri_telefon_numarası FROM Müşteriler WHERE müşteri_no NOT IN (SELECT müşteri_no FROM Müşteri_Adres_Geçmişi)`
- vi (ours): Hiển thị tên và số điện thoại của khách hàng không có thông tin địa chỉ.
- vi (MultiSpider): Hiển thị tên và số điện thoại của khách hàng không có thông tin địa chỉ .

## spider-train-02658 (local_govt_mdm)

- SQL: `SELECT DISTINCT T2.source_system_code FROM customer_master_index AS T1 JOIN cmi_cross_references AS T2 ON T1.master_customer_id  =  T2.master_customer_id WHERE T1.cmi_details  =  'Gottlieb ,  Becker and Wyman'`
- EN: What are the distinct cross reference source system codes which are related to the master customer details 'Gottlieb, Becker and Wyman'?
- es (MultiSpider): ¿Cuáles son los distintos códigos del sistema fuente de referencia cruzada que están relacionados con los detalles del cliente maestro ''Gottlieb, Becker y Wyman''?
- tr (TURSpider): Efendi müşteri ayrıntıları 'Gottlieb, Becker and Wyman' ile ilgili farklı cross referans kaynak sistemi kodları nelerdir?
- tr SQL: `SELECT DISTINCT T2.kaynak_sistem_kodu FROM Müşteri_Efendi_İndeksi AS T1 JOIN CMI_Cross_Referansları AS T2 ON T1.efendi_müşteri_no = T2.efendi_müşteri_no WHERE T1.cmi_ayrıntıları = 'Gottlieb , Becker and Wyman'`
- vi (ours): Liệt kê các mã hệ thống nguồn tham chiếu chéo khác nhau có liên quan đến thông tin khách hàng chính 'Gottlieb, Becker and Wyman'.
- vi (MultiSpider): Cho biết mã hệ thống nguồn của các tham chiếu chéo có liên quan đến chi tiết của các khách hàng ' Gottlieb , Becker và Wyman ' .

## spider-train-06148 (music_4)

- SQL: `SELECT avg(Age) FROM artist`
- EN: What is the average age of all artists?
- es (MultiSpider): ¿Cuál es la edad media de todos los artistas?
- tr (TURSpider): Bütün sanatçıların ortalama yaşı nedir?
- tr SQL: `SELECT avg(yaş) FROM sanatçı`
- vi (ours): Tuổi trung bình của tất cả các nghệ sĩ là bao nhiêu?
- vi (MultiSpider): Độ tuổi trung bình của tất cả các nghệ sĩ là bao nhiêu ?

## spider-train-03415 (hr_1)

- SQL: `SELECT * FROM  departments WHERE department_name  =  'Marketing'`
- EN: What is all the information about the Marketing department?
- es (MultiSpider): ¿Cuál es toda la información sobre el departamento de ''marketing''?
- tr (TURSpider): Pazarlama departmanıyla alakalı bütün bilgiler nelerdir?
- tr SQL: `SELECT * FROM departmanlar WHERE DEPARTMAN_İSMİ = 'Pazarlama'`
- vi (ours): Tất cả thông tin về phòng Marketing?
- vi (MultiSpider): Cho biết tất cả thông tin liên quan đến bộ phận ' tiếp thị ' .

## spider-train-00028 (farm)

- SQL: `SELECT max(Cows) ,  min(Cows) FROM farm`
- EN: Return the maximum and minimum number of cows across all farms.
- es (MultiSpider): Devuelve el número máximo y mínimo de vacas en todas las granjas.
- tr (TURSpider): Bütün çiftlikler arasında maksimum ve minimum inek sayısını döndür.
- tr SQL: `SELECT max(İnekler) , min(İnekler) FROM çiftlik`
- vi (ours): Trả về số lượng bò tối đa và tối thiểu trên tất cả các trang trại.
- vi (MultiSpider): Cho biết số lượng bò nhiều nhất và ít nhất trên tất cả các trang trại .

## spider-train-01970 (products_for_hire)

- SQL: `SELECT first_name ,  last_name ,  gender_mf FROM customers WHERE good_or_bad_customer  =  'good' ORDER BY last_name`
- EN: What are the first name, last name, and gender of all the good customers? Order by their last name.
- es (MultiSpider): ¿Cuáles son el nombre, apellido y sexo de todos los ''good'' clientes? Ordene por su apellido.
- tr (TURSpider): Bütün iyi müşterilerin isimleri, soyadları ve cinsiyetleri nelerdir? Soyadlarına göre sırala.
- tr SQL: `SELECT ilk_isim , soyad , cinsiyet_ke FROM Müşteriler WHERE iyi_ya_da_kötü_müşteri = 'iyi' ORDER BY soyad`
- vi (ours): Tên đầu tiên, họ và giới tính của tất cả khách hàng tốt. Sắp xếp theo họ của khách hàng.
- vi (MultiSpider): Cho biết tên , họ và giới tính của tất cả các khách hàng ' tốt ' ? Sắp xếp kết quả theo họ của từng người .

## spider-train-05670 (dorm_1)

- SQL: `SELECT dorm_name FROM dorm WHERE gender  =  'F'`
- EN: What are the names of the all-female dorms?
- es (MultiSpider): ¿Cuáles son los nombres de los dormitorios para ''all-femal''?
- tr (TURSpider): Tamamı kadınlardan oluşan yurtların isimleri nelerdir?
- tr SQL: `SELECT yurt_ismi FROM Yurt WHERE cinsiyet = 'K'`
- vi (ours): Tên của tất cả các ký túc xá dành cho nữ là gì?
- vi (MultiSpider): Những ký túc xá chỉ có nữ sinh có tên là gì ?

## spider-train-04508 (document_management)

- SQL: `SELECT avg(access_count) FROM documents`
- EN: What is the average access count of documents?
- es (MultiSpider): ¿Cuál es la cantidad de acceso medio de documentos?
- tr (TURSpider): Dokümanların ortalama erişim sayısı nedir?
- tr SQL: `SELECT avg(erişim_sayısı) FROM Dokümanlar`
- vi (ours): Trung bình lượt truy cập của các tài liệu là bao nhiêu?
- vi (MultiSpider): Số lượng truy cập trung bình trên tất cả các tài liệu là bao nhiêu ?

## spider-train-03414 (hr_1)

- SQL: `SELECT * FROM  departments WHERE department_name  =  'Marketing'`
- EN: Display all the information about the department Marketing.
- es (MultiSpider): Muestre toda la información sobre el departamento de ''Marketing''.
- tr (TURSpider): Pazarlama departmanıyla ilgili tüm bilgileri görüntüle.
- tr SQL: `SELECT * FROM departmanlar WHERE DEPARTMAN_İSMİ = 'Pazarlama'`
- vi (ours): Hiển thị toàn bộ thông tin về phòng ban Marketing.
- vi (MultiSpider): Hiển thị tất cả các thông tin về bộ phận ' tiếp thị ' .

## spider-train-01938 (cinema)

- SQL: `SELECT DISTINCT LOCATION FROM cinema`
- EN: Find the distinct locations that has a cinema.
- es (MultiSpider): Encuentra las distintas ubicaciones que tiene un cine.
- tr (TURSpider): Sinema olan farklı konumları bulun.
- tr SQL: `SELECT DISTINCT Konum FROM sinema`
- vi (ours): Tìm các địa điểm khác nhau có rạp chiếu phim.
- vi (MultiSpider): Tìm những địa điểm khác nhau nơi có một vài rạp chiếu phim .

## spider-train-02578 (inn_1)

- SQL: `SELECT T2.roomName FROM Reservations AS T1 JOIN Rooms AS T2 ON T1.Room  =  T2.RoomId GROUP BY T1.Room ORDER BY count(*) DESC LIMIT 1;`
- EN: Which room has the largest number of reservations?
- es (MultiSpider): ¿Qué habitación tiene la mayor cantidad de reservas?
- tr (TURSpider): En fazla sayıda rezervasyonu olan oda hangisidir?
- tr SQL: `SELECT T2.oda_ismi FROM rezervasyonlar AS T1 JOIN odalar AS T2 ON T1.oda_no = T2.oda_no GROUP BY T1.oda_no ORDER BY count(*) DESC LIMIT 1;`
- vi (ours): Phòng nào có số lượng đặt chỗ lớn nhất?
- vi (MultiSpider): Phòng nào có nhiều lượt đặt phòng nhất ?

## spider-train-04493 (decoration_competition)

- SQL: `SELECT T2.Name ,  T1.Name FROM college AS T1 JOIN member AS T2 ON T1.College_ID  =  T2.College_ID`
- EN: Show the names of members and names of colleges they go to.
- es (MultiSpider): Muestre los nombres de los miembros y los nombres de las universidades a las que asisten.
- tr (TURSpider): Üyelerin isimlerini ve gittikleri üniversitelerin isimlerini göster.
- tr SQL: `SELECT T2.İsim , T1.İsim FROM üniversite AS T1 JOIN üye AS T2 ON T1.Üniversite_No = T2.Üniversite_No`
- vi (ours): Hiển thị tên của các thành viên và tên của các trường đại học mà họ theo học.
- vi (MultiSpider): Hiển thị tên của các thành viên và tên của các trường đại học mà họ đang theo học .

## spider-train-01322 (performance_attendance)

- SQL: `SELECT Name FROM member WHERE Member_ID NOT IN (SELECT Member_ID FROM member_attendance)`
- EN: List the names of members who did not attend any performance.
- es (MultiSpider): Enumere los nombres de los miembros que no asistieron a ninguna función.
- tr (TURSpider): Herhangi bir gösteriye katılmamış üyelerin isimlerini sırala.
- tr SQL: `SELECT İsim FROM üye WHERE Üye_No NOT IN (SELECT Üye_No FROM üye_katılımı)`
- vi (ours): Liệt kê tên của các thành viên chưa tham dự buổi diễn nào.
- vi (MultiSpider): Liệt kê tên của các thành viên không tham dự bất kỳ buổi biểu diễn nào .

## spider-train-01279 (game_injury)

- SQL: `SELECT average_attendance FROM stadium WHERE capacity_percentage  >  100`
- EN: What is the average attendance of stadiums with capacity percentage higher than 100%?
- es (MultiSpider): ¿Cuál es la asistencia media de estadios con porcentaje de capacidad superior al 100%?
- tr (TURSpider): Kapasite yüzdesi %100'den fazla olan stadyumların ortalama katılımı nedir?
- tr SQL: `SELECT ortalama_katılım FROM stadyum WHERE kapasite_yüzdesi > 100`
- vi (ours): Số người tham dự trung bình của các sân vận động có tỷ lệ sức chứa trên 100% là bao nhiêu?
- vi (MultiSpider): Số lượng khán giả trung bình của các sân vận động có tỉ lệ phần trăm sức chứa cao hơn 100% là bao nhiêu ?

## spider-train-04951 (soccer_2)

- SQL: `SELECT count(*) FROM Player WHERE HS  >  1000`
- EN: How many players have more than 1000 hours of training?
- es (MultiSpider): ¿Cuántos jugadores tienen más de 1000 horas de entrenamiento?
- tr (TURSpider): 1000 saatten fazla antenman yapmış kaç tane oyuncu var?
- tr SQL: `SELECT count(*) FROM Oyuncu WHERE HS > 1000`
- vi (ours): Có bao nhiêu người chơi có hơn 1000 giờ luyện tập?
- vi (MultiSpider): Có bao nhiêu cầu thủ đã luyện tập nhiều hơn 1000 giờ ?

## spider-train-01300 (soccer_1)

- SQL: `SELECT DISTINCT T1.player_name FROM Player AS T1 JOIN Player_Attributes AS T2 ON T1.player_api_id = T2.player_api_id WHERE T2.crossing  >  90 AND T2.preferred_foot  =  "right"`
- EN: List the names of all players who have a crossing score higher than 90 and prefer their right foot.
- es (MultiSpider): Enumere los nombres de todos los jugadores que tienen una puntuación de cruce superior a 90 y prefieren su pie derecho.
- tr (TURSpider): Orta açma skoru 90'dan büyük olan ve sağ ayağını tercih eden bütün oyuncuların isimlerini listele.
- tr SQL: `SELECT DISTINCT T1.oyuncu_ismi FROM Oyuncu AS T1 JOIN Oyuncu_Özellikleri AS T2 ON T1.oyuncu_api_no = T2.oyuncu_api_no WHERE T2.orta_açma > 90 AND T2.tercih_ettiği_ayak = "sağ"`
- vi (ours): Liệt kê tên của tất cả các cầu thủ có điểm crossing lớn hơn 90 và thuận chân phải.
- vi (MultiSpider): Liệt kê tên của tất cả những cầu thủ có điểm tạt bóng cao hơn 90 và thuận chân phải .

## spider-train-04646 (college_3)

- SQL: `SELECT DPhone FROM DEPARTMENT WHERE Room  =  268`
- EN: What are the phones of departments in Room 268?
- es (MultiSpider): ¿Cuáles son los teléfonos de los departamentos del aula 268?
- tr (TURSpider): 268 numaralı odadaki departmanların telefonları nelerdir?
- tr SQL: `SELECT telefon FROM departman WHERE oda = 268`
- vi (ours): Điện thoại của các phòng ban ở Phòng 268 là gì?
- vi (MultiSpider): Cho biết số điện thoại của các khoa nằm ở phòng 268 .

## spider-train-04552 (company_office)

- SQL: `SELECT avg(Profits_billion) FROM Companies`
- EN: What are the average profits of companies?
- es (MultiSpider): ¿Cuáles son los beneficios medios de las empresas?
- tr (TURSpider): Şirketlerin ortalama kârları nelerdir?
- tr SQL: `SELECT avg(kâr_milyar) FROM şirketler`
- vi (ours): Lợi nhuận trung bình của các công ty là bao nhiêu?
- vi (MultiSpider): Cho biết lợi nhuận trung bình của tất cả các công ty ?

## spider-train-03171 (station_weather)

- SQL: `SELECT t2.id ,  t2.local_authority FROM weekly_weather AS t1 JOIN station AS t2 ON t1.station_id  =  t2.id GROUP BY t1.station_id HAVING max(t1.precipitation)  >  50`
- EN: Find the id and local authority of the station whose maximum precipitation is higher than 50.
- es (MultiSpider): Encuentre la identificación y la autoridad local de la estación cuya precipitación máxima es superior a 50.
- tr (TURSpider): Maksimum yağış 50'den yüksek olan istasyonun numarasını ve yerel yönetimini bul.
- tr SQL: `SELECT t2.istasyon_no , t2.yerel_yönetim FROM haftalık_hava_durumu AS t1 JOIN istasyon AS t2 ON t1.istasyon_no = t2.istasyon_no GROUP BY t1.istasyon_no HAVING max(t1.yağış_miktarı) > 50`
- vi (ours): Tìm id và cơ quan địa phương của trạm có lượng mưa tối đa lớn hơn 50.
- vi (MultiSpider): Tìm id và chính quyền địa phương của ga tàu có lượng mưa tối đa cao hơn 50 .

## spider-train-00662 (journal_committee)

- SQL: `SELECT T2.Name FROM journal_committee AS T1 JOIN editor AS T2 ON T1.Editor_ID  =  T2.Editor_ID JOIN journal AS T3 ON T1.Journal_ID  =  T3.Journal_ID WHERE T3.Sales  >  3000`
- EN: Show the names of editors that are on the committee of journals with sales bigger than 3000.
- es (MultiSpider): Muestre los nombres de los editores que están en el comité de revistas con ventas superiores a 3000.
- tr (TURSpider): Satışı 3000'ün üstünde olan dergilerin komitesinde olan editörlerin isimlerini göster.
- tr SQL: `SELECT T2.İsim FROM dergi_komitesi AS T1 JOIN editör AS T2 ON T1.Editör_NO = T2.Editör_NO JOIN dergi AS T3 ON T1.Dergi_NO = T3.Dergi_NO WHERE T3.Satışlar > 3000`
- vi (ours): Cho biết tên của các biên tập viên nằm trong ủy ban của các tạp chí có doanh số lớn hơn 3000.
- vi (MultiSpider): Hiển thị tên của các biên tập viên thuộc ban biên tập tạp chí có doanh số cao hơn 3000 .

## spider-train-06270 (city_record)

- SQL: `SELECT host_city FROM hosting_city ORDER BY YEAR DESC LIMIT 1`
- EN: Find the city that hosted some events in the most recent year. What is the id of this city?
- es (MultiSpider): Busque la ciudad que acogió algunos eventos en el último año. ¿Cuál es la identificación de esta ciudad?
- tr (TURSpider): Son yılda bazı etkinliklere ev sahipliği yapan şehri bul. Bu şehrin numarası nedir?
- tr SQL: `SELECT Evsahibi_No FROM evsahibi_şehir ORDER BY Yıl DESC LIMIT 1`
- vi (ours): Tìm thành phố đã đăng cai một số sự kiện trong năm gần đây nhất. id của thành phố này là gì?
- vi (MultiSpider): Tìm thành phố đã tổ chức một số sự kiện vào năm gần đây nhất . Id của thành phố này là gì ?

## spider-train-01692 (epinions_1)

- SQL: `SELECT count(*) FROM review`
- EN: Find the number of reviews.
- es (MultiSpider): Encuentre el número de comentarios.
- tr (TURSpider): İnceleme sayısını bul.
- tr SQL: `SELECT count(*) FROM inceleme`
- vi (ours): Tìm số lượng nhận xét.
- vi (MultiSpider): Tìm số lượng các đánh giá .

## spider-train-04945 (soccer_2)

- SQL: `SELECT sum(enr) FROM College`
- EN: What is the total enrollment number of all colleges?
- es (MultiSpider): ¿Cuál es el número total de inscripciones de todas las universidades?
- tr (TURSpider): Bütün üniversitelerin toplam kayıtlı sayısı nedir?
- tr SQL: `SELECT sum(enr) FROM Üniversite`
- vi (ours): Tổng số sinh viên ghi danh của tất cả các trường là bao nhiêu?
- vi (MultiSpider): Cho biết tổng số lượng sinh viên của tất cả các trường đại học ?

## spider-train-01118 (climbing)

- SQL: `SELECT max(Points) FROM climber WHERE Country  =  "United Kingdom"`
- EN: Return the maximum number of points for climbers from the United Kingdom.
- es (MultiSpider): Devuelva el número máximo de puntos para escaladores del Reino Unido.
- tr (TURSpider): Birleşik Krallık'tan gelen dağcıların maksimum puanını döndür.
- tr SQL: `SELECT max(Puan) FROM dağcı WHERE Ülke = "Birleşik Krallık"`
- vi (ours): Trả về số điểm tối đa của những người leo núi từ Vương quốc Anh.
- vi (MultiSpider): Cho biết số điểm tối đa mà những người leo núi đến từ ' Vương quốc Anh ' đạt được .

## spider-train-03739 (program_share)

- SQL: `SELECT name ,  origin ,  OWNER FROM program`
- EN: List the name, origin and owner of each program.
- es (MultiSpider): Indique el nombre, origen y propietario de cada programa.
- tr (TURSpider): Her programın ismini, menşeiyini ve sahibini listele.
- tr SQL: `SELECT İsim , Menşei , Sahip FROM program`
- vi (ours): Liệt kê tên, nguồn gốc và chủ sở hữu của mỗi chương trình.
- vi (MultiSpider): Liệt kê tên , nơi sản xuất và chủ sở hữu của mỗi chương trình .

## spider-train-04716 (department_store)

- SQL: `SELECT T1.address_details FROM addresses AS T1 JOIN customer_addresses AS T2 ON T1.address_id  =  T2.address_id WHERE T2.customer_id  =  10`
- EN: Return the address of customer 10.
- es (MultiSpider): Devuelva la dirección del cliente 10.
- tr (TURSpider): Farklı ürün türlerinin sayısını sayın.
- tr SQL: `SELECT T1.adres_detayları FROM adresler AS T1 JOIN müşteri_adresleri AS T2 ON T1.adres_no = T2.adres_no WHERE T2.müşteri_no = 10`
- vi (ours): Trả về địa chỉ của khách hàng số 10.
- vi (MultiSpider): Cho biết địa chỉ của khách hàng mang mã số id 10 .

## spider-train-02265 (entrepreneur)

- SQL: `SELECT count(*) FROM entrepreneur`
- EN: Count the number of entrepreneurs.
- es (MultiSpider): Cuente el número de emprendedores.
- tr (TURSpider): Girişimci sayısını say.
- tr SQL: `SELECT count(*) FROM girişimci`
- vi (ours): Đếm số lượng doanh nhân.
- vi (MultiSpider): Đếm số lượng doanh nhân .

## spider-train-00992 (university_basketball)

- SQL: `SELECT t2.team_name ,  t2.ACC_Regular_Season FROM university AS t1 JOIN basketball_match AS t2 ON t1.school_id  =  t2.school_id ORDER BY t1.founded LIMIT 1`
- EN: What is the team name and acc regular season score of the school that was founded for the longest time?
- es (MultiSpider): ¿Cuál es el nombre del equipo y la puntuación de la temporada regular de la universidad que se fundó durante más tiempo?
- tr (TURSpider): En erken kurulan üniversitenin takım ismi ve konferanstaki durumu nelerdir?
- tr SQL: `SELECT t2.takım_ismi , t2.konferans_galibiyet_mağlubiyet FROM üniversite AS t1 JOIN basketbol_maçı AS t2 ON t1.üniversite_no = t2.üniversite_no ORDER BY t1.kuruluş_yılı LIMIT 1`
- vi (ours): Cho biết tên đội bóng và điểm số mùa giải ACC của trường có lịch sử thành lập lâu đời nhất.
- vi (MultiSpider): Liệt kê tên đội và mùa giải acc của trường được thành lập lâu đời nhất ?

## spider-train-00675 (customers_card_transactions)

- SQL: `SELECT T2.customer_first_name ,  T2.customer_last_name ,  T2.customer_phone FROM Accounts AS T1 JOIN Customers AS T2 ON T1.customer_id  =  T2.customer_id WHERE T1.account_name  =  "162"`
- EN: Give the full name and phone of the customer who has the account name 162.
- es (MultiSpider): Proporcione el nombre completo y el teléfono del cliente que tiene el nombre de la cuenta ''162''.
- tr (TURSpider): Hesap adı 162 olan müşterinin tam adını ve telefonunu verin.
- tr SQL: `SELECT T2.müşteri_adı , T2.müşteri_soyadı , T2.müşteri_telno FROM Hesaplar AS T1 JOIN Müşteriler AS T2 ON T1.müşteri_no = T2.müşteri_no WHERE T1.hesap_adı = "162"`
- vi (ours): Cung cấp họ và tên đầy đủ cùng số điện thoại của khách hàng có tên tài khoản 162.
- vi (MultiSpider): Cho biết tên đầy đủ và điện thoại của khách hàng có tên tài khoản là 162 .

## spider-train-02704 (storm_record)

- SQL: `SELECT avg(damage_millions_USD) ,  max(damage_millions_USD) FROM storm WHERE max_speed  >  1000`
- EN: What is the average and maximum damage in millions for storms that had a max speed over 1000?
- es (MultiSpider): ¿Cuál es el daño medio y máximo en millones para las tormentas que tuvieron una velocidad máxima superior a 1000?
- tr (TURSpider): Maksimum hızı 1000'in üstünde olan fırtınaların milyon cinsinden ortalama ve maksimum hasarı nedir?
- tr SQL: `SELECT avg(Hasar_milyon_USD) , max(Hasar_milyon_USD) FROM fırtına WHERE Maksimum_hızı > 1000`
- vi (ours): Mức thiệt hại trung bình và thiệt hại tối đa (tính theo đơn vị triệu) của những cơn bão có tốc độ tối đa trên 1000 là bao nhiêu?
- vi (MultiSpider): Mức thiệt hại trung bình và mức thiệt hại tối đa tính theo triệu usd gây ra bởi các cơn bão có tốc độ tối đa trên 1000 là bao nhiêu ?

## spider-train-03722 (mountain_photos)

- SQL: `SELECT count(DISTINCT brand) FROM camera_lens`
- EN: How many different kinds of lens brands are there?
- es (MultiSpider): ¿Cuántos tipos diferentes de marcas de lentes existen?
- tr (TURSpider): Kaç farklı lens markası vardır?
- tr SQL: `SELECT count(DISTINCT marka) FROM kamera_lensi`
- vi (ours): Có bao nhiêu loại thương hiệu ống kính khác nhau?
- vi (MultiSpider): Có bao nhiêu loại nhãn hiệu ống kính máy ảnh khác nhau ?

## spider-train-01122 (climbing)

- SQL: `SELECT Name FROM mountain ORDER BY Name ASC`
- EN: Give the names of mountains in alphabetical order.
- es (MultiSpider): Dé los nombres de las montañas en orden alfabético.
- tr (TURSpider): Dağ isimlerini alfabetik sıraya göre ver.
- tr SQL: `SELECT İsim FROM dağ ORDER BY İsim ASC`
- vi (ours): Đưa tên các ngọn núi theo thứ tự chữ cái.
- vi (MultiSpider): Cho biết tên của các ngọn núi theo thứ tự bảng chữ cái .

## spider-train-02806 (news_report)

- SQL: `SELECT Name FROM journalist WHERE Nationality  =  "England" OR Nationality  =  "Wales"`
- EN: Show the names of journalists from "England" or "Wales".
- es (MultiSpider): Muestre los nombres de periodistas de "England" o "Wales".
- tr (TURSpider): "İngiliz" veya "Galli"den olan gazetecilerin isimlerini göster.
- tr SQL: `SELECT İsim FROM Gazeteci WHERE Milliyet = "İngiliz" OR Milliyet = "Galli"`
- vi (ours): Hiển thị tên của các nhà báo từ "England" hoặc "Wales".
- vi (MultiSpider): Hiển thị tên của các nhà báo đến từ ' Anh ' hoặc ' Xứ Wales ' .
