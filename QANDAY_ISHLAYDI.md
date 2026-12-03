# uz-stt: loyiha qanday ishlaydi

O'zbekcha audioni matnga aylantiradigan, kim nima deganini ajratadigan lokal servis. Faqat CPU'da ishlaydi. Internet
ham, pullik API ham kerak emas, audio kompyuterdan tashqariga chiqmaydi.

## Umumiy sxema

```
Brauzer (http://<server>:8080)
  │  fayl yuklash yoki mikrofon
  ▼
uz-stt server — Rust, port 8080
  ├─ ffmpeg ........ istalgan formatni (mp3, ogg, m4a...) 16 kHz audioga o'giradi
  ├─ stereo? ....... ikki kanalda qo'ng'iroqning ikki tomoni bo'lsa, har kanal alohida ishlanadi
  ├─ tinyasr ....... nutq → so'zlar + har so'zning vaqti
  └─ "Gapiruvchilarni ajratish" yoqilgan bo'lsa → diarizer
                                                    │
diarizer — Python, port 8081 (faqat shu kompyuter ichida)
  1. Sanash ............ Nemotron-3 (2 xil rejim) + Sortformer: necha kishi gapiryapti
  2. Ajratish .......... sherpa-onnx: audioni shuncha odam orasida bo'ladi
  3. Tanish ovozlar .... voices/Robot.wav kabi namunalar bilan solishtiradi → "Robot"
  4. Qayta guruhlash ... har bo'lak ovozini alohida tekshirib, xatolarni tuzatadi
                                                    │
  ◄──────────── bo'laklar: (boshlanish, tugash, odam) ┘
  ▼
Birlashtirish: har so'z vaqti bo'yicha o'z odamiga beriladi, chegaralar pauzaga moslanadi
  ▼
Sahifa: shkalali pleyer (har odamga alohida yo'lak), odam kartalari, karaoke matn
```

## Ikki xizmat

| Xizmat | Til | Port | Vazifasi |
|---|---|---|---|
| `uz-stt` | Rust | 8080 | Sahifa, API, matnga aylantirish, real vaqt rejimi |
| `diarizer/service.py` | Python | 8081 | Kim qachon gapirganini aniqlaydi (og'ir modellar shu yerda) |

Ular alohida, chunki matn modeli Rust'da ishlaydi, NVIDIA modellari esa faqat Python'da (PyTorch) ishlaydi.

## Foydalanilgan repolar va modellar

### Matnga aylantirish

| Nima | Nima qiladi | Bizda qanday ishlatiladi | Litsenziya |
|---|---|---|---|
| [tinyasr](https://github.com/dkaraush/tinyasr) | Telegram'ning yangi ovozli yozish (dictation) funksiyasi ortidagi nutq tanish kutubxonasi | `vendor/tinyasr` ga o'zgarishsiz ko'chirilgan. Server uni kutubxona sifatida chaqiradi | GPL-3.0 |
| `uz.tzf.gz` modeli | tinyasr'ning o'zbekcha modeli (Zipformer2). Lotin, kirill, lotin + rus so'zlari va ingliz tilini biladi | Matn va har so'zning boshlanish/tugash vaqtini beradi | YODAS v3 (CC BY 3.0) asosida, kotib.ai bilan o'qitilgan |
| Silero VAD | Audioda nutq bor joylarni topadi | tinyasr ichida: audioni gaplarga bo'ladi | MIT |
| ffmpeg | Audio/video formatlarni o'qiydi | Har qanday faylni 16 kHz mono'ga o'giradi | LGPL/GPL |
| axum, tokio | Rust veb-server kutubxonalari | HTTP API, WebSocket, fon vazifalari | MIT |

Model o'zbek harflarini qisqa yozadi (`ş ç ö ğ`). `to_standard_latin` (`src/lib.rs`) ularni `sh ch o' g'` ga
almashtiradi.

### Gapiruvchilarni ajratish (diarization)

| Nima | Nima qiladi | Bizda qanday ishlatiladi | Litsenziya |
|---|---|---|---|
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | ONNX modellarini CPU'da tez ishlatadigan nutq kutubxonasi | Asosiy ajratuvchi: quyidagi ikki modelni ishlatadi va ovozlarni guruhlaydi | Apache-2.0 |
| pyannote segmentation-3.0 | 10 s lik oynalarda nutq qayerda ekanini va gapiruvchi qayerda almashganini topadi | Audioni "bir odam gapirgan" bo'laklarga bo'ladi | MIT |
| NVIDIA TitaNet-large | Ovozdan "ovoz izi" (embedding) oladi. Bir odamning ovozlari bir-biriga o'xshash chiqadi | Bo'laklarni odamlarga guruhlaydi, robotni tanishda va qayta guruhlashda ishlatiladi | CC BY 4.0 |
| [NVIDIA Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) | "Kim qachon gapirdi"ni to'g'ridan-to'g'ri chiqaradigan model | Faqat **sanash** uchun, ikki rejimda: butun fayl (offline) va oqimli (streaming) | OpenMDW-1.1 |
| [NVIDIA Sortformer 4spk v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) | Xuddi shunday model, 4 kishigacha | Uchinchi **sanovchi** | NVIDIA Open Model License |
| PyTorch, transformers, NeMo | NVIDIA modellarini ishga tushiradigan kutubxonalar | Nemotron transformers orqali, Sortformer NeMo orqali ishlaydi | BSD / Apache-2.0 |

Modellar o'zbek tilini bilishi shart emas: ular so'zni emas, ovozning o'zini tahlil qiladi.

### Faqat test va o'lchash uchun

| Nima | Vazifasi |
|---|---|
| Google FLEURS (`uz_uz`) | O'zbekcha o'qilgan nutq. Matn aniqligini va sun'iy suhbatlarda diarizatsiyani o'lchashda ishlatildi |
| pyannote.metrics | Diarizatsiya xatosini (DER) hisoblaydi |
| `diarization-bench/` | Barcha taqqoslashlar, skriptlar va natijalar (`RESULTS.md`) |

## Fayl yuklanganda nima bo'ladi

1. **Yuklash.** Sahifa faylni `POST /api/jobs` ga yuboradi, ish raqamini oladi va har 0.7 s da holatini so'raydi.
   Progress shu ma'lumotdan chiziladi.
2. **O'qish.** ffmpeg faylni 16 kHz mono audioga o'giradi.
3. **Matn.** tinyasr nutqni so'zlarga aylantiradi (beam 4: har qadamda 4 ta variantni solishtiradi). 220 s qo'ng'iroq
   taxminan 6 s da tayyor bo'ladi va matn sahifada darhol chiqadi.
4. **Gapiruvchilar** (matn bilan bir vaqtda, diarizer'da):
   - **Sanash.** Uch model odamlarni sanaydi va eng katta son olinadi. Har bir model ba'zan bir kishini o'tkazib
     yuboradi, lekin testda hech qachon uchalasi bitta faylda adashmagan. Jami 1 s dan kam gapirgan "odam"
     sanalmaydi. "Necha kishi" tanlansa, bu qadam o'tkazib yuboriladi va ish ancha tezlashadi (220 s audio uchun
     160 s o'rniga 25 s).
   - **Ajratish.** sherpa-onnx audioni bo'laklarga bo'ladi, har bo'lakning ovoz izini oladi va ularni o'sha son
     bo'yicha guruhlaydi.
   - **Tanish ovozlar.** Har bo'lak `diarizer/voices/` dagi namunalar bilan solishtiriladi. O'xshashlik 0.7 dan
     yuqori bo'lsa, bo'lakka namunaning nomi beriladi ("Robot"). IVR robot ovozi har qo'ng'iroqda bir xil
     (ikki qo'ng'iroq orasida 0.93), operatorlar esa undan uzoq (0.35–0.45).
   - **Qayta guruhlash.** Segmentatsiya modeli bir 10 s lik oyna ichidagi ikki o'xshash ovozni (masalan, robot va
     ayol operator) bitta odam deb olishi mumkin. Shuning uchun har bo'lakning ovoz izi alohida olinib, bo'laklar
     qaytadan guruhlanadi. Bu qadam noto'g'ri odamga berilgan nutqni 2.0% dan 0.7% ga tushirdi.
   - **Ustma-ust gapirish.** sherpa-onnx har lahzani faqat bitta odamga beradi. Nemotron streaming modeli esa ikki
     kishi bir vaqtda gapirganini ko'ra oladi. U shunday deb topgan joylarda ikkala odam ham gapiryapti deb
     belgilanadi (robot bundan mustasno). Testda topilgan ustma-ust nutq 27.9% dan 34.8% ga oshdi, belgilanganining
     97.5% i to'g'ri. Bu qadam faqat "avto" rejimda ishlaydi (odamlar soni berilmaganda).
   - **Ovoz balandligi.** Har odamning o'rtacha ovoz balandligi (Hz) o'lchanadi: 170 Hz dan past bo'lsa
     "erkak ovozi", yuqori bo'lsa "ayol ovozi" deb yoziladi. Bu taxmin. Testda mijozlar 130 va 157 Hz, operatorlar
     va robot 186–262 Hz chiqdi.
5. **Birlashtirish** (`src/lib.rs`). Har so'z o'rtasi qaysi bo'lakka tushsa, o'sha odamga beriladi. Bir odam gapi
   orasida qolgan yolg'iz qisqa so'z shu odamga qaytariladi.
   - **Chegarani moslash.** Diarizer ikki odam orasidagi chegarani ko'pincha yarim soniya erta yoki kech qo'yadi,
     shunda 1–2 so'z boshqa odamga o'tib ketadi. Chegara gap o'rtasiga tushsa, u 4 so'z ichidagi eng yaxshi pauzaga
     ko'chiriladi. Gap tugagan joy (nuqta yoki so'roq belgisi) qo'shimcha ball oladi. Masalan, operator savolining
     boshi oldingi odamga tushib qolgan bo'lsa, endi butun savol operatorga beriladi.
   - Ketma-ket so'zlar bitta gapga yig'iladi. Odam almashganda yoki 2 s dan uzun pauzada gap yangi qatordan
     boshlanadi.
   - Odamlar birinchi gapirgan tartibida raqamlanadi, tanish ovozlar esa oxirida nomi bilan chiqadi.
6. **Sahifa.**
   - **Pleyer va shkala:** har odam uchun alohida yo'lak. Bloklar diarizer eshitgan ovoz bo'yicha chiziladi, shuning
     uchun ikki kishi bir vaqtda gapirsa, ikkala yo'lakda ham blok bo'ladi. Pastdagi to'q sariq "Ustma-ust" yo'lagi
     shu joylarni ko'rsatadi, matnda esa ular ostiga nuqtali chiziq tortiladi. Ijro chizig'i yurib
     boradi. Zoom, tezlik (0.75–2×), oldingi va keyingi gapga o'tish bor. Klaviatura: bo'sh joy tugmasi va ← →.
   - **Odam kartalari:** qancha vaqt gapirgani, ulushi, so'zlar soni, daqiqasiga necha so'z aytgani, necha marta
     gapirgani va ovoz bo'yicha taxmin.
   - **Matn:** aytilayotgan so'z karaoke kabi belgilanadi. So'z yoki blok bosilsa, audio o'sha joydan boshlanadi.
     Odamning kartasi yoki nomi bosilsa, faqat uning gaplari eshitiladi.

## Stereo qo'ng'iroqlar

ATS qo'ng'iroqning ikki tomonini alohida kanalga yoza oladi (Asterisk: `MixMonitor` ga `D` opsiyasi, FreeSWITCH:
`RECORD_STEREO=true`). Server har bir faylni tekshiradi. Agar ba'zi joylarda chap kanal ancha baland, boshqa
joylarda esa o'ng kanal ancha baland bo'lsa, demak kanallarda qo'ng'iroqning ikki tomoni yozilgan. Shunda:

- har kanal alohida matnga aylanadi, ikki kishi bir vaqtda gapirsa ham ikkalasining gapi chiqadi;
- bir kanalga ikkinchi tomondan sizib o'tgan ovoz (aks-sado) olib tashlanadi;
- gapiruvchilar har kanalda alohida ajratiladi (masalan, operator kanalida robot va operatorlar);
- shkalada har yo'lak yonida kanal raqami ko'rinadi.

Mono fayl, jumladan mono qo'ng'iroqning ikki kanalga nusxalangani, odatdagidek ishlanadi. Sun'iy stereo qo'ng'iroqda
tekshirildi: robot, operator (ayol) va mijoz (erkak) to'g'ri ajratildi, ustma-ust gaplar ikkalasi ham chiqdi.

## Real vaqt rejimi ("Real vaqtda")

Mikrofon → brauzer ovozni 16 kHz ga o'giradi → WebSocket (`/ws/stream`) → tinyasr oqimli rejimi → gapirgan sari
taxminiy matn (`partial`) va yakuniy matn (`commit`) qaytadi. Matn ovozdan 0.3–0.5 s orqada keladi. Bu rejimda
gapiruvchilar ajratilmaydi.

## O'lchangan natijalar (Apple M4, 4 oqim)

| Nima | Natija |
|---|---|
| Matn xatosi (WER, FLEURS o'qilgan nutq) | 12.9% (beam 4), real vaqtdan 33 marta tez |
| Diarizatsiya, 19 ta sun'iy suhbat + 1 ta haqiqiy | Noto'g'ri odamga berilgan nutq 0.7%, odamlar soni 20 tadan 20 tasida to'g'ri |
| Haqiqiy qo'ng'iroqlar (2 tasi qo'lda tekshirildi) | Robot, operatorlar va mijoz to'g'ri ajratildi. Chegarani moslash 7 ta so'zni to'g'ri odamga qaytardi |
| 220 s qo'ng'iroq | Matn ~6 s, gapiruvchilar ~160 s (son berilsa ~25 s) |

## Cheklovlar

- **Ustma-ust gapirish.** Mono yozuvda bitta matn chiqadi: ikki kishi bir vaqtda gapirsa, shkalada ikkala yo'lak
  yonadi, lekin so'zlar faqat bittasiniki bo'lib yoziladi, ikkinchisining gapi ko'pincha tushib qoladi. Ustma-ust
  joylarning taxminan uchdan biri topiladi (topilgani deyarli doim to'g'ri). Stereo yozuvda har tomon alohida
  yoziladi, bu muammo yo'q.
- **Chegarani moslash qoidasi** faqat 2 ta haqiqiy qo'ng'iroqda sozlangan. Ko'proq qo'ng'iroqda tekshirish kerak.
- **Diarizer bir vaqtda bitta fayl** bilan ishlaydi, qolganlari navbatda turadi. Bunda matn kutmaydi, faqat
  gapiruvchilar keyinroq chiqadi.
- **Mikrofon** faqat `localhost` yoki HTTPS orqali ochilganda ishlaydi (brauzer cheklovi). Tarmoqdagi boshqa
  kompyuterdan faqat fayl yuklash mumkin.
- **Yangi robot ovozlari** (boshqa IVR, mobil operatorning "abonent band" xabari) uchun `diarizer/voices/` ga
  namuna qo'shish kerak.
- **Litsenziya:** tinyasr GPL-3.0. Servis sifatida ishlatish mumkin, manba kodini ochish shart emas. Lekin dasturni
  (binary yoki ilova) tarqatsangiz, manba kodini ham berishingiz kerak.

## Fayllar xaritasi

| Fayl / papka | Ichida nima bor |
|---|---|
| `src/lib.rs` | Matnga aylantirish, stereo aniqlash, so'zlarni odamlarga taqsimlash, chegarani moslash, real vaqt sessiyasi |
| `src/main.rs` | Veb-server: API, ishlar (jobs) va progress, stereo kanallar, WebSocket, diarizer bilan aloqa |
| `static/index.html` | Test sahifasi: real vaqt, fayl yuklash, progress, shkalali pleyer, kartalar, karaoke |
| `diarizer/service.py` | Diarizer: sanash, ajratish, tanish ovozlar, qayta guruhlash, ovoz balandligi |
| `diarizer/models/` | pyannote segmentation va TitaNet (ONNX), `diarizer/fetch_models.sh` yuklab oladi |
| `diarizer/voices/` | Tanish ovoz namunalari (`Robot.wav`). Haqiqiy qo'ng'iroqdan kesiladi, git'ga kirmaydi |
| `vendor/tinyasr/`, `models/` | tinyasr kodi va o'zbekcha model |
| `diarization-bench/` | Modellarni taqqoslash: test ma'lumotlari, skriptlar, `RESULTS.md` |
| `README.md` | Ishga tushirish, sozlamalar va API'ning to'liq tavsifi |

## Ishga tushirish

Har bir tizim (macOS, Linux, Windows) uchun batafsil, Rust o'rnatishdan boshlab: [ORNATISH.md](ORNATISH.md).

Kerak: Rust 1.85+, `ffmpeg`, gapiruvchilarni ajratish uchun yana Python 3.12 va [uv](https://docs.astral.sh/uv/)
(`brew install uv`). Diarizer ~3 GB joy oladi: Python paketlari 1.5 GB, ONNX modellar 110 MB, birinchi ishga
tushishda Hugging Face'dan yuklanadigan NVIDIA modellari 1.2 GB (ochiq, token kerak emas). Diarizer bo'lmasa ham
oddiy matnga aylantirish ishlaydi.

```bash
git clone https://github.com/mfs1011/uz-stt.git && cd uz-stt

# 1. Diarizer: bir marta muhit va modellar, keyin servis ("diarizer ready" chiqquncha kuting)
uv venv --python 3.12 diarizer/.venv
uv pip install --python diarizer/.venv/bin/python -r diarizer/requirements.txt
diarizer/fetch_models.sh
diarizer/.venv/bin/python diarizer/service.py

# 2. Server (tarmoqdagi boshqa kompyuterlar uchun HOST=0.0.0.0)
cargo build --release
HOST=0.0.0.0 ./target/release/uz-stt
```

Keyin brauzerda `http://<server IP>:8080` ni oching.
