# O'rnatish qo'llanmasi

uz-stt ikki qismdan iborat:

| Qism | Nima qiladi | Kerakmi | Nima o'rnatiladi | Joy |
|---|---|---|---|---|
| **Server** (Rust) | Ovozni matnga aylantiradi, sahifani ochadi | Har doim | Git, Rust (cargo), ffmpeg | ~2 GB |
| **Diarizer** (Python) | Kim qachon gapirganini ajratadi | Ixtiyoriy | uv, Python 3.12 | ~3 GB |

Diarizer bo'lmasa ham matnga aylantirish ishlaydi, faqat "Gapiruvchilarni ajratish" belgilansa xato chiqadi.

Tezkor yo'l:

| Kompyuter | Server | Diarizer |
|---|---|---|
| macOS | [macOS](#macos) | [Diarizer](#diarizer-macos-linux-wsl2) |
| Linux (Ubuntu, Debian) | [Linux](#linux-ubuntu-debian) | [Diarizer](#diarizer-macos-linux-wsl2) |
| Windows | [Windows: WSL2](#a-wsl2-tavsiya-etiladi), hammasi shu yerda | xuddi shu WSL2 ichida |
| Windows, faqat matn | [Windows: to'g'ridan-to'g'ri](#b-togridan-togri-windows-faqat-matn) | yo'q |

## Cargo nima, u bo'lmasa nima bo'ladi?

`cargo` — Rust tilining build vositasi, Rust bilan birga o'rnatiladi. Server Rust'da yozilgan va hozircha tayyor
`.exe` yoki binary fayl yo'q, shuning uchun uni bir marta `cargo build` bilan yig'ish kerak. Terminal
`cargo: command not found` (Windows'da `'cargo' is not recognized`) desa, Rust o'rnatilmagan yoki terminal
o'rnatishdan keyin qayta ochilmagan. Quyida har bir tizim uchun o'rnatish bor, 5–10 daqiqa oladi.

Rust faqat yig'ish uchun kerak. Yig'ilgan `target/release/uz-stt` (Windows'da `uz-stt.exe`) faylini `models/`
papkasi bilan birga xuddi shu tizimdagi boshqa kompyuterga ko'chirsa bo'ladi: u yerda faqat ffmpeg kerak
(Windows'da yana Microsoft Visual C++ Redistributable, ko'p kompyuterlarda u allaqachon bor). Dastur
`models/` papkasini joriy papkadan qidiradi, shuning uchun uni `models/` turgan papkadan ishga tushiring.

## macOS

```bash
# Homebrew yo'q bo'lsa, avval https://brew.sh dagi bir qatorli buyruq
brew install git ffmpeg

# Rust (cargo bilan birga)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
cargo --version                  # 1.85 yoki yangiroq bo'lishi kerak

git clone https://github.com/mfs1011/uz-stt.git
cd uz-stt
cargo build --release            # birinchi marta 1–3 daqiqa
./target/release/uz-stt          # http://127.0.0.1:8080
```

Brauzerda http://127.0.0.1:8080 ni oching.

## Linux (Ubuntu, Debian)

```bash
sudo apt update
sudo apt install -y git ffmpeg build-essential curl

curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
cargo --version

git clone https://github.com/mfs1011/uz-stt.git
cd uz-stt
cargo build --release
./target/release/uz-stt
```

`build-essential` Rust'ga kerakli linker'ni (`cc`) beradi. Boshqa distributivlarda: Fedora
`sudo dnf install git ffmpeg gcc curl` (ffmpeg uchun RPM Fusion kerak), Arch `sudo pacman -S git ffmpeg base-devel`.

## Windows

### A. WSL2 (tavsiya etiladi)

WSL2 — Windows ichidagi Linux. Diarizer'ning NVIDIA NeMo kutubxonasi Windows'ni rasman qo'llab-quvvatlamaydi,
shuning uchun hammasini (server va diarizer) WSL2 ichida ishlatish eng oson yo'l. Brauzer Windows'ning o'zida qoladi.

1. PowerShell'ni **administrator** sifatida oching va kompyuterni qayta yoqing:

   ```powershell
   wsl --install
   ```

2. Qayta yoqilgandan keyin "Ubuntu" oynasi ochiladi. Foydalanuvchi nomi va parol o'ylab toping (bu Linux ichidagi
   alohida parol).
3. O'sha Ubuntu oynasida [Linux](#linux-ubuntu-debian) bo'limidagi buyruqlarni bajaring. Repo'ni Linux ichidagi
   uy papkasiga (`~`) clone qiling, `/mnt/c/...` ga emas: u yerda build ancha sekin.
4. Serverni Windows brauzeri ko'radigan qilib ishga tushiring:

   ```bash
   HOST=0.0.0.0 ./target/release/uz-stt
   ```

5. Windows brauzerida http://localhost:8080 ni oching. `localhost` bo'lgani uchun mikrofon ham ishlaydi.

Keyingi safar faqat Ubuntu'ni ochib, `cd uz-stt` va 4-qadamdagi buyruqni bajaring.

### B. To'g'ridan-to'g'ri Windows (faqat matn)

Kim gapirganini ajratish kerak bo'lmasa, server Windows'ning o'zida ham yig'iladi. PowerShell'da:

```powershell
winget install --id Git.Git -e
winget install --id Gyan.FFmpeg -e
winget install --id Rustlang.Rustup -e

# Rust'ga Microsoft C++ linker kerak (Visual Studio Build Tools, ~2-4 GB)
winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

Hammasi o'rnatilgach, **yangi** PowerShell oynasini oching (aks holda `cargo` va `ffmpeg` topilmaydi):

```powershell
cargo --version                  # "no default toolchain" desa: rustup default stable
git clone https://github.com/mfs1011/uz-stt.git
cd uz-stt
cargo build --release
.\target\release\uz-stt.exe      # http://127.0.0.1:8080
```

Tarmoqdagi boshqa kompyuterlar uchun:

```powershell
$env:HOST = "0.0.0.0"; .\target\release\uz-stt.exe
```

Windows Firewall ruxsat so'rasa, "Private networks" uchun ruxsat bering.

## Diarizer (macOS, Linux, WSL2)

Serverdan alohida, ikkinchi terminalda ishlaydi. Hamma buyruqlar `uz-stt` papkasi ichida bajariladi.

```bash
# uv: Python va paketlarni o'rnatuvchi (macOS'da brew install uv ham bo'ladi)
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"      # yoki terminalni qayta oching

# Python 3.12 muhiti (uv Python'ni o'zi yuklab oladi)
uv venv --python 3.12 diarizer/.venv

# Paketlar (~1.5 GB). macOS:
uv pip install --python diarizer/.venv/bin/python -r diarizer/requirements.txt
# Linux va WSL2: torch'ning CPU versiyasi bilan. Oddiy buyruq GPU (CUDA) versiyasini oladi, bu bir necha GB ortiqcha.
uv pip install --python diarizer/.venv/bin/python -r diarizer/requirements.txt "torch==2.15.0+cpu" \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match

# ONNX modellar (~110 MB)
diarizer/fetch_models.sh

# Ishga tushirish. Birinchi marta NVIDIA modellarini (1.2 GB) Hugging Face'dan yuklaydi, token kerak emas.
diarizer/.venv/bin/python diarizer/service.py
```

`diarizer ready` yozuvi chiqqach, sahifada "Gapiruvchilarni ajratish" belgisini qo'yib fayl yuklang. Keyingi
safarlar faqat oxirgi buyruq kerak.

IVR robot ovozini nomi bilan ("Robot") ajratish uchun uning bir necha soniyalik yolg'iz ovozini
`diarizer/voices/Robot.wav` ga qo'ying (16 kHz mono) va diarizer'ni qayta ishga tushiring:

```bash
ffmpeg -i qongiroq.mp3 -ss 0.1 -to 3.5 -ac 1 -ar 16000 diarizer/voices/Robot.wav
```

## Ishlayotganini tekshirish

```bash
curl http://127.0.0.1:8080/health          # {"languages":[...],"ok":true}
curl -X POST --data-binary @samples/fleurs-uz/10002654614769396659.wav http://127.0.0.1:8080/api/transcribe
```

## Muammolar

| Xato | Sabab va yechim |
|---|---|
| `cargo: command not found` | Rust o'rnatilmagan yoki terminal qayta ochilmagan. `source "$HOME/.cargo/env"` yoki yangi terminal. |
| `feature 'edition2024' is required` | Rust eski. `rustup update` |
| ``linker `cc` not found`` (Linux) | `sudo apt install build-essential` |
| ``linker `link.exe` not found`` (Windows) | Visual Studio Build Tools o'rnatilmagan, yuqoridagi `winget ... BuildTools` buyrug'i. |
| `failed to load models` | Dastur `models/` papkasini topmadi. `uz-stt` papkasi ichidan ishga tushiring yoki `MODELS_DIR=/yo'l/models`. |
| `ffmpeg not found or failed to start` | ffmpeg o'rnatilmagan yoki `PATH` da yo'q. O'rnatib, terminalni qayta oching. |
| `cannot bind 127.0.0.1:8080` | Port band (server allaqachon ishlayapti). Boshqa port: `PORT=8090`. |
| `diarizer not reachable` (503) | Diarizer ishga tushmagan yoki hali `diarizer ready` demagan. |
| Mikrofon ishlamaydi | Brauzer mikrofonni faqat `localhost` yoki HTTPS'da beradi. Boshqa kompyuterdan faqat fayl yuklash ishlaydi. |

Sinalgan: macOS (Apple M4), to'liq. Linux va Windows'da hali sinab ko'rilmagan: kod toza Rust, unda faqat Unix'ga
xos joy yo'q, Python paketlarining kerakli versiyalari ikkala tizim uchun ham topiladi (tekshirilgan), lekin build va
ishga tushirish u yerda sinalmagan. Muammo chiqsa, xato matni bilan issue oching.
