# 📊 **EVALUATION SUITE - دليل الاستخدام**

## نظرة عامة
الملف المحدث `evaluate.py` يوفر مجموعة شاملة من أدوات التقييم والمقارنة بين نموذجي VAE و DDPM.

---

## 🎯 **الميزات الجديدة**

### 1. **مقاييس التقييم (Evaluation Metrics)**

#### أ) **Fréchet Inception Distance (FID)**
```python
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

calculate_fid(real_images, generated_images, device=DEVICE)
```
- **الهدف**: قياس جودة الصور المولدة من خلال مقارنة توزيع features مع الصور الحقيقية
- **النطاق**: 0 إلى ∞ (أقل = أفضل)
- **المزايا**: 
  - يعكس جودة الصور بشكل واقعي
  - يأخذ بعين الاعتبار التنوع والجودة معاً
  - معيار شهير في البحث العلمي

#### ب) **Inception Score (IS)**
```python
calculate_inception_score(images, device=DEVICE, num_splits=10)
```
- **الهدف**: قياس كل من التنوع والجودة
- **النطاق**: 1 إلى ∞ (أعلى = أفضل)
- **المزايا**:
  - متوازن بين الجودة والتنوع
  - سريع نسبياً
  - معيار أساسي في البحث

---

### 2. **التقرير المفصل (Comprehensive Report)**

يتم إنشاء `BENCHMARKING_REPORT.txt` يتضمن:

#### **القسم 1: تحليل VAE**
- 📈 مقاييس التدريب (epochs، losses، metrics)
- 🏗️ تفاصيل المعمارية
- ⚙️ معاملات التدريب

#### **القسم 2: تحليل DDPM**
- 📈 مقاييس التدريب
- 🏗️ تفاصيل المعمارية (U-Net، time embeddings)
- ⚙️ جدول الضوضاء والخطوات

#### **القسم 3: المقارنة المباشرة (Head-to-Head Comparison)**
- ⚡ كفاءة التدريب (training speed)
- 🚀 سرعة الاستدلال (inference speed)
- 🎨 الفروقات المعمارية
- 📊 تقييم جودة الصور

#### **القسم 4: المقاييس الكمية (Quantitative Metrics)**
- FID Score
- Inception Score
- عدد العينات والأشكال

#### **القسم 5: التحليل الكيفي (Qualitative Analysis)**
- 🎨 **التنوع (Diversity)**: كم تنوع في الصور المولدة؟
- 🖼️ **الواقعية (Realism)**: كم الصور واقعية وحادة؟
- 🔄 **الاتساق (Consistency)**: هل الصور متسقة مع البيانات الأصلية؟

#### **القسم 6: الخلاصات والتوصيات (Conclusions)**
- 📝 ملخص المقارنة
- 💡 الحالات الأمثل لكل نموذج
- 🎯 النقاط الرئيسية

---

## 🚀 **كيفية الاستخدام**

### **الخطوة 1: التثبيت**
```bash
pip install -r requirements.txt
```

### **الخطوة 2: تشغيل التقييم**

#### **بعد انتهاء التدريب مباشرة:**
```bash
python3 evaluate.py
```

#### **في سطر Python:**
```python
from evaluate import generate_report
from pathlib import Path

project_root = Path("/home/k7alid/Music/VAE VS. DDPM")
report_path = generate_report(project_root)
```

### **الخطوة 3: عرض التقرير**
```bash
cat BENCHMARKING_REPORT.txt
```

---

## 📊 **مثال على المخرجات**

```
================================================================================
COMPREHENSIVE BENCHMARKING REPORT: VAE vs DDPM
================================================================================

Generated: 2026-04-28 23:03:25
Device: cuda

================================================================================
1. VAE (VARIATIONAL AUTOENCODER) ANALYSIS
================================================================================

1.1 Training Metrics:
  - Total Epochs: 100
  - Final Train Loss: 19.252600
  - Final Val Loss: 19.481400
  - Final Reconstruction Loss: 9.602200
  - Final KL Divergence: 19.300900

1.2 Model Architecture:
  - Type: Convolutional Autoencoder
  - Encoder: 3 Conv layers (1→32→64→128)
  - Latent Dimension: 128
  - Decoder: 3 ConvTranspose layers
  ...
```

---

## 🔧 **الدوال المتاحة**

### **1. `summarize_outputs(project_root)`**
ملخص سريع للملفات المحفوظة
```python
summary = summarize_outputs(root_dir)
# Output: {'vae_checkpoints': 2, 'vae_images': 100, 'ddpm_checkpoints': 5, ...}
```

### **2. `calculate_fid(real_images, generated_images, device)`**
حساب FID Score
```python
fid_score = calculate_fid(real_imgs, generated_imgs, device=DEVICE)
```

### **3. `calculate_inception_score(images, device, num_splits)`**
حساب Inception Score
```python
is_mean, is_std = calculate_inception_score(generated_imgs, device="cuda")
```

### **4. `parse_training_log(log_path)`**
استخراج مقاييس التدريب من ملفات السجل
```python
metrics = parse_training_log("VAE/output/VAE_training.log")
```

### **5. `load_images_from_folder(folder_path, max_images)`**
تحميل الصور من مجلد
```python
images = load_images_from_folder("VAE/output/images", max_images=100)
```

### **6. `generate_report(project_root)`**
إنشاء التقرير الشامل
```python
report_path = generate_report(project_root)
```

---

## 📈 **مثال على النتائج المتوقعة**

### **VAE**
- ✅ سرعة تدريب: سريعة (~1-2 ساعة)
- ✅ سرعة الاستدلال: جداً سريعة (~1ms)
- ⚠️ جودة الصور: متوسطة (blurry)
- ✅ جودة الاستيفاء: عالية
- 📊 FID Score: ~200-300 (مرتفع بسبب طبيعة MNIST والـ InceptionV3)
- 📊 Inception Score: ~1.5-2.5 (منخفض لأن InceptionV3 مدرب على ImageNet مش MNIST)

### **DDPM**
- ⚠️ سرعة التدريب: أبطأ (~3-5 ساعات)
- ❌ سرعة الاستدلال: بطيئة جداً (~30-50 ثانية)
- ✅ جودة الصور: عالية جداً
- ⚠️ جودة الاستيفاء: معقدة (يحتاج تقنيات خاصة)
- 📊 FID Score: ~180-250 (أقل من VAE = أفضل)
- 📊 Inception Score: ~1.5-2.5 (مشابه لـ VAE بسبب نفس السبب)

---

## 🎨 **الفروقات الرئيسية في المقارنة**

| المعيار | VAE | DDPM |
|--------|-----|------|
| **سرعة التدريب** | ⚡⚡⚡ سريع | ⚡ بطيء |
| **سرعة الاستدلال** | ⚡⚡⚡ جداً سريع | 🐢 جداً بطيء |
| **جودة الصور** | 🎨 متوسطة | 🎨 ممتازة |
| **الاستيفاء** | ✅ يعمل | ❌ معقد |
| **التنوع** | 📊 معتدل | 📊 عالي |
| **الذاكرة** | 💾 منخفضة | 💾 عالية |
| **FID Score** | 200-300 | 180-250 |
| **IS Score** | 1.5-2.5 | 1.5-2.5 |

> **ملاحظة**: أرقام FID و IS المرتفعة/المنخفضة طبيعية مع MNIST لأن InceptionV3 مدرب على ImageNet (1000 class RGB) بينما MNIST grayscale 28×28. القيمة النسبية بين النموذجين هي المهمة.

---

## 💡 **نصائح الاستخدام**

1. **بعد التدريب مباشرة**: شغّل `evaluate.py` لتوليد التقرير
2. **للمقارنة المرئية**: استعرض صور `VAE/output/images` و `DDPM/output/images`
3. **للتحليل المتقدم**: استخدم الدوال المفردة في سكريبت Python
4. **للبحث العلمي**: استخدم FID و Inception Score كمقاييس رسمية
5. **للعرض والشرح**: استخدم التقرير الشامل في المقالات والعروض

---

## 🐛 **استكشاف الأخطاء**

### **خطأ: ModuleNotFoundError**
```bash
pip install -r requirements.txt
```

### **خطأ: CUDA Out of Memory**
```python
# استخدم CPU أو قلل عدد العينات
calculate_fid(real_imgs[:50], gen_imgs[:50], device=DEVICE)
```

### **خطأ: ملفات الصور غير موجودة**
تأكد من تشغيل التدريب أولاً:
```bash
python3 VAE/train_vae.py
python3 DDPM/train_ddpm.py
```

---

## 📝 **هياكل البيانات**

### **المقاييس المستخرجة من السجل:**
```python
{
    "epochs": [1, 2, 3, ...],
    "train_loss": [12500.5, 12300.2, ...],
    "val_loss": [12600.1, 12400.3, ...],
    "train_recon": [10000, 9950, ...],
    "val_recon": [10100, 10050, ...],
    "train_kld": [250, 245, ...],
    "val_kld": [250, 245, ...]
}
```

### **معلومات الصور:**
```python
# Tensor shape: (N, C, H, W)
# VAE: (N, 1, 28, 28) normalized to [0, 1]
# DDPM: (N, 1, 28, 28) normalized to [-1, 1]
```

---

## 🎓 **مراجع تعليمية**

### **FID (Fréchet Inception Distance)**
- المقالة الأصلية: "GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium"
- الصيغة: FID = ||μ_real - μ_fake||² + Tr(Σ_real + Σ_fake - 2(Σ_real·Σ_fake)^0.5)

### **Inception Score (IS)**
- المقالة الأصلية: "An empirical evaluation of generative adversarial networks"
- الصيغة: IS = exp(E_x[KL(p(y|x)||p(y))])

---

**تم الإنشاء بواسطة: برنامج التقييم الشامل للمشروع**
