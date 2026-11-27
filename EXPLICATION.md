# شرح المشروع: Reconnaissance du Locuteur (التعرف على المتكلم)

> الشرح بالعربي، والكلمات التقنية بالفرنسية (مع معناها) باش تتعوّد عليها.

---

## 0. الفكرة في جملة

الـ application تسمع **صوت** (voix) وتقولك **شكون يحكي** (qui parle) من بين الناس اللي سجّلتهم قبل.

```
صوت (.wav)
   ↓  lire_audio()          قراءة الملف
   ↓  mfcc()                تحويل الصوت لأرقام
empreinte vocale (40 رقم)   بصمة الصوت
   ↓  modèle SVC            النموذج اللي تعلّم
اسم الشخص + confiance       (النتيجة + نسبة الثقة)
```

⚠️ **Reconnaissance du locuteur** = شكون قال (qui parle).
**Reconnaissance vocale** = شنوة قال (quoi). موش نفس الشي.

---

## 1. الملفات (La structure du projet)

| الملف | شنوة يعمل | الـ étape |
|---|---|---|
| `config.py` | كل الإعدادات (paramètres) في بلاصة وحدة | - |
| `features.py` | قراءة الصوت + حساب MFCC (بصمة الصوت) | 2 و 3 |
| `train.py` | تدريب النموذج + قياس الدقة | 4 و 5 |
| `predict.py` | معرفة شكون يحكي في ملف جديد | 6 |
| `app.py` | الواجهة (interface) بـ Streamlit | 6 |
| `make_demo_data.py` | يصنع أصوات اصطناعية (robot) للتجربة | اختياري |
| `requirements.txt` | قائمة المكتبات للتثبيت | - |

وكي تسجّل، البرنامج يخلق dossier اسمو `data/` فيه dossier لكل شخص:

```
data/
├── ahmed/   ← تسجيلات أحمد (.wav)
├── sara/
└── ali/
```

---

## 2. شرح كل ملف

### 2.1 `config.py` — الإعدادات

هنا نبدّلو القيم من غير ما نلمسو الكود. أهم القيم:

- `SAMPLE_RATE = 16000`: **fréquence d'échantillonnage**. الصوت يتحوّل لـ 16000 رقم في الثانية.
- `N_MFCC = 20`: عدد معاملات MFCC اللي نخليوهم.
- `MIN_ENREGISTREMENTS = 6`: أقل عدد تسجيلات لكل شخص باش يتدرّب النموذج.
- `SEUIL_CONFIANCE = 0.50`: إذا الثقة أقل من 50 % نقولو "Inconnu" (غير معروف).

### 2.2 `features.py` — من الصوت للأرقام

الكمبيوتر ما يفهمش الصوت كيما هو، يفهم أرقام. هذا الملف يعمل جوج حوايج:

**أ) `lire_audio()` — قراءة الملف**
- يقرا ملف WAV.
- إذا stéréo (جوج canaux) يحوّلو لـ mono (canal واحد) بالمتوسط.
- إذا الـ sample rate موش 16000 (مثلا 44100) يبدّلو لـ 16000 (**rééchantillonnage**).
- يعمل **normalisation**: أعلى صوت يولي 1، باش حجم الصوت (volume) ما يأثرش.

**ب) `mfcc()` — حساب بصمة الصوت (MFCC)**
MFCC = Mel-Frequency Cepstral Coefficients. هذي الطريقة الأشهر باش نمثّلو الصوت كيما تسمعو الأذن البشرية. الخطوات:

1. **Pré-emphase**: نقوّيو الأصوات الحادة (aigus) شوية.
2. **Découpage en trames**: نقطعو الصوت لقطع صغيرة (trames) كل وحدة 25 ms، وكل 10 ms نبدا وحدة جديدة (فما chevauchement يعني تداخل).
3. **Suppression du silence**: نحيو القطع الصامتة (اللي أضعف من أقوى قطعة بـ 35 dB).
4. **Fenêtre de Hamming**: نلينو أطراف كل قطعة باش ما يكونش فيها قطع حاد.
5. **FFT**: نحوّلو من "الوقت" لـ "الترددات" (fréquences): شنوة الترددات الموجودة في كل قطعة.
6. **Filtres Mel + logarithme**: نجمّعو الترددات بـ 26 فلتر على **échelle Mel** (كيما الأذن: تفرّق الترددات الخفيفة (graves) أحسن من الحادة).
7. **DCT**: نضغطو المعلومات ونخليو 20 معامل (coefficients). نحيو المعامل الأول (0) على خاطرو يتبع volume.

النتيجة: لكل قطعة 20 رقم.

**ج) `empreinte_vocale()` — بصمة الصوت (empreinte vocale)**
التسجيل فيه برشا قطع، والنموذج يحب vecteur (قائمة أرقام) بحجم ثابت. فنحسبو لكل معامل:
- **moyenne** (المتوسط) = 20 رقم
- **écart-type** (مدى التغيّر) = 20 رقم

يعني **40 رقم** لكل تسجيل = بصمة الصوت.

### 2.3 `train.py` — التدريب (Entraînement)

الخطوات:

1. **`lister_personnes()`**: يقرا `data/` ويلقى كل شخص وتسجيلاتو.
2. يحسب بصمة (40 رقم) لكل تسجيل → `X` (البصمات) و `y` (الأسماء).
3. يتأكد: فما على الأقل 2 أشخاص، و6 تسجيلات لكل شخص.
4. **Test**: يقسم الداتا: **75 %** باش يتعلّم و**25 %** باش يتجرّب بتسجيلات ما شافهاش (`train_test_split`). هكا نعرفو **précision** (نسبة النجاح) الحقيقية.
5. **Modèle final**: يتعلّم بكل الداتا ويتسجّل في `modele.joblib`.

النموذج (Pipeline) فيه 3 حوايج:
- **StandardScaler**: يوحّد مقياس الأرقام (كل الأرقام في نفس المستوى).
- **SVC** (Support Vector Machine): يرسم حدود بين أصوات الناس.
- **CalibratedClassifierCV**: يحوّل قرار SVC لنسب مئوية (probabilités) باش نعرفو كيفاش واثق.

**Matrice de confusion**: جدول فيه صف لكل شخص حقيقي وعمود لكل شخص متوقّع. الأرقام في القطر (diagonale) = صحيح. أي رقم خارج القطر = غلطة (مثلا نحسب أحمد على أنو سارة).

### 2.4 `predict.py` — التعرف

- `charger_modele()`: يحمّل `modele.joblib`.
- `predire()`: يحسب بصمة الصوت الجديد، ويعطي النموذج، فيرجّع: **الاسم** + **confiance** + نسبة كل شخص.
- إذا confiance < 50 % يرجّع "Inconnu".

### 2.5 `app.py` — الواجهة (Streamlit)

3 onglets (tabs):
1. **Ajouter des voix**: تكتب الاسم، تسجّل بالميكرو (ولا ترفع ملفات .wav)، وتضغط "Sauvegarder". الجدول يوريك عدد التسجيلات لكل شخص.
2. **Entraîner**: تضغط "Entraîner le modèle"، وتشوف الـ précision والـ matrice de confusion.
3. **Reconnaître**: تحكي (ولا ترفع ملف) والـ application تقولك "C'est ..." مع الثقة ورسم بياني (bar chart).

---

## 3. كيفاش تخدّمو (خطوة خطوة)

**1) التثبيت (Installation)** — في terminal داخل dossier المشروع:
```
pip install -r requirements.txt
```

**2) تجربة سريعة بأصوات اصطناعية (من غير تسجيل):**
```
python make_demo_data.py
python train.py data_demo modele_demo.joblib
python predict.py data_demo/voix_grave/voix_grave_01.wav modele_demo.joblib
```

**3) تخدم الـ application:**
```
streamlit run app.py
```
المتصفح (navigateur) يتحل وحدو. ⚠️ لازم تكون داخل dossier المشروع.

**4) داخل الـ application:**
1. Onglet 1: سجّل **10 إلى 20 تسجيل** لكل شخص (على الأقل 2 أشخاص).
2. Onglet 2: دوس "Entraîner".
3. Onglet 3: جرّب صوت جديد.

---

## 4. نصايح باش تكون الدقة مليحة

- سجّل في بلاصة هادية (قلّ bruit)، ونفس الميكرو.
- 10 لـ 20 تسجيل لكل شخص، 5 لـ 10 ثواني.
- قول **جمل مختلفة** في كل تسجيل، وسجّل في **أوقات مختلفة** (موش كلها في دقيقة وحدة).
- جرّب في الآخر بتسجيلات جدد ما دخلوش في التدريب.
- خُذ **موافقة** (consentement) من كل واحد تسجّلو.

---

## 5. الحدود (Limites) — مهم للتقرير

- النظام يعرف **بين الناس اللي تدرّبو عليهم برك** (ensemble fermé). إذا واحد غريب حكى، النموذج غالبا يعطيه اسم أقرب شخص. حتى الـ seuil (50 %) ما يضمنش يلقط الغريب. في تجربتي بصوت اصطناعي غريب، النموذج قال "voix_aigue" بثقة 85 %.
- الدقة 100 % اللي شفتها كانت على **أصوات اصطناعية** وهي سهلة برشا. بالأصوات الحقيقية الدقة تنقص وتتبع جودة التسجيل وعدد الناس.
- ميكرو مختلف، ضجيج، ولا مرض (زكام) يخلّو الدقة تنقص.
- ما تستعملوش للأمان (sécurité / authentification): ممكن يتخدع بتسجيل صوتي.

---

## 6. باش تطوّر المشروع (pour aller plus loin)

- زيد **delta MFCC** (تغيّر المعاملات مع الوقت).
- جرّب **GMM** (Gaussian Mixture Model)، الطريقة الكلاسيكية في speaker recognition.
- جرّب **réseaux de neurones** (CNN) ولا نماذج جاهزة كيما **ECAPA-TDNN** (مكتبة SpeechBrain).
- استعمل dataset كبير: **VoxCeleb** ولا **LibriSpeech**.

---

## 7. Vocabulaire (المفردات)

| Français | عربي |
|---|---|
| Locuteur | المتكلم |
| Voix | الصوت |
| Enregistrement | تسجيل |
| Bruit | ضجيج |
| Silence | صمت |
| Trame | قطعة صغيرة من الصوت |
| Empreinte vocale | بصمة الصوت |
| Caractéristiques | خصائص |
| Entraînement | تدريب |
| Modèle | نموذج |
| Précision | دقة |
| Confiance | ثقة |
| Inconnu | غير معروف |
| Matrice de confusion | جدول الأخطاء |
| Base de données | قاعدة بيانات |
| Interface | واجهة |
| Fichier | ملف |
| Dossier | مجلد |
