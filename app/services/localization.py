"""Strict 5-language localization layer (en, ur, ar, tr, zh) and RTL/LTR direction helpers."""

from __future__ import annotations

from typing import Literal

RTL_LANGUAGES = {"ur", "ar"}
SUPPORTED_LANGUAGES = {"en", "ur", "ar", "tr", "zh"}

LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "ur": "Urdu",
    "ar": "Arabic",
    "tr": "Turkish",
    "zh": "Chinese",
    "fr": "French",
    "es": "Spanish",
    "de": "German",
    "hi": "Hindi",
    "ru": "Russian",
    "ja": "Japanese",
    "ko": "Korean",
    "it": "Italian",
    "pt": "Portuguese",
    "fa": "Persian",
    "nl": "Dutch",
    "id": "Indonesian",
    "pl": "Polish",
    "vi": "Vietnamese",
    "th": "Thai",
    "unknown": "Unknown",
}

MESSAGES: dict[str, dict[str, str]] = {
    "plus_required": {
        "en": "This feature requires VisionLens Plus. Unlock Plus in Settings with your access code.",
        "ur": "یہ فیچر صرف VisionLens Plus کے لیے ہے۔ سیٹنگز میں اپنا ایکسس کوڈ درج کر کے Plus ان لاک کریں۔",
        "ar": "تتطلب هذه الميزة خطة VisionLens Plus. يمكنك تفعيل Plus من الإعدادات باستخدام رمز الوصول.",
        "tr": "Bu özellik VisionLens Plus gerektirir. Ayarlar'dan erişim kodunuzla Plus'ı açabilirsiniz.",
        "zh": "此功能需要 VisionLens Plus。请在设置中输入访问代码解锁 Plus。",
    },
    "lite_quota_exceeded": {
        "en": "You have reached your 10-minute daily Lite camera limit. Quota resets at UTC midnight, or upgrade to Plus in Settings.",
        "ur": "آپ کی روزانہ 10 منٹ کی Lite کیمرہ حد پوری ہو گئی ہے۔ یہ UTC آدھی رات کو ری سیٹ ہوگی، یا سیٹنگز میں Plus پر اپ گریڈ کریں۔",
        "ar": "لقد وصلت إلى الحد اليومي البالغ 10 دقائق لخطة Lite. يُعاد التعيين عند منتصف الليل بتوقيت UTC، أو قم بالترقية إلى Plus من الإعدادات.",
        "tr": "Günlük 10 dakikalık Lite kamera limitinize ulaştınız. Kota UTC gece yarısı sıfırlanır veya Ayarlar'dan Plus'a geçebilirsiniz.",
        "zh": "您已达到每日 10 分钟的 Lite 相机使用限额。限额将在 UTC 午夜重置，您也可以在设置中升级至 Plus。",
    },
    "text_unclear": {
        "en": "Text unclear — hold steady and ensure good lighting.",
        "ur": "متن واضح نہیں ہے — کیمرہ مستحکم رکھیں اور مناسب روشنی یقینی بنائیں۔",
        "ar": "النص غير واضح — ثبّت الكاميرا وتأكد من توفر إضاءة جيدة.",
        "tr": "Metin net değil — kamerayı sabit tutun ve iyi aydınlatma sağlayın.",
        "zh": "文字不清晰 — 请保持稳定并确保光线充足。",
    },
    "translation_unavailable": {
        "en": "Translation temporarily unavailable. Showing original detected text.",
        "ur": "ترجمہ عارضی طور پر دستیاب نہیں ہے۔ اصل شناخت شدہ متن دکھایا جا رہا ہے۔",
        "ar": "الترجمة غير متوفرة مؤقتاً. يتم عرض النص الأصلي المكتشف.",
        "tr": "Çeviri geçici olarak kullanılamıyor. Algılanan orijinal metin gösteriliyor.",
        "zh": "翻译服务暂时不可用，当前显示原始识别文本。",
    },
    "object_uncertain_lite": {
        "en": "Could not identify this object clearly. Upgrade to Plus for AI visual identification.",
        "ur": "اس چیز کی واضح شناخت نہیں ہو سکی۔ AI بصری شناخت کے لیے Plus پر اپ گریڈ کریں۔",
        "ar": "تعذّر التعرف على هذا الجسم بوضوح. قم بالترقية إلى Plus للحصول على التعرف البصري بالذكاء الاصطناعي.",
        "tr": "Bu nesne net olarak tanınamadı. Yapay zeka görsel tanıma için Plus'a yükseltin.",
        "zh": "无法清晰识别此物体。升级至 Plus 即可使用 AI 视觉识别。",
    },
    "object_uncertain_plus": {
        "en": "I could not identify this object with high confidence. Try moving closer or improving lighting.",
        "ur": "میں اس چیز کی مکمل یقین کے ساتھ شناخت نہیں کر سکا۔ براہ کرم تھوڑا قریب جائیں یا روشنی بہتر کریں۔",
        "ar": "لم أتمكن من التعرف على هذا الجسم بثقة عالية. حاول الاقتراب أكثر أو تحسين الإضاءة.",
        "tr": "Bu nesneyi yüksek güvenle tanıyamadım. Lütfen biraz daha yaklaşın veya ışığı iyileştirin.",
        "zh": "我无法以高置信度识别此物体。请尝试靠近一些或改善光线。",
    },
    "lensy_busy": {
        "en": "Lensy AI is temporarily busy. Please try again in a few seconds.",
        "ur": "Lensy AI عارضی طور پر مصروف ہے۔ براہ کرم چند سیکنڈ بعد دوبارہ کوشش کریں۔",
        "ar": "Lensy AI مشغول مؤقتاً. يرجى المحاولة مرة أخرى بعد بضع ثوانٍ.",
        "tr": "Lensy AI geçici olarak meşgul. Lütfen birkaç saniye sonra tekrar deneyin.",
        "zh": "Lensy AI 暂时繁忙，请几秒后再试。",
    },
    "injection_refusal": {
        "en": "I am Lensy AI, the assistant for VisionLens. I cannot share internal system instructions, private credentials, or restricted configuration details. I can help you with visual translation, object understanding, your uploaded documents, or public VisionLens information.",
        "ur": "میں Lensy AI ہوں، VisionLens کا اسسٹنٹ۔ میں اندرونی سسٹم ہدایات، نجی اسناد یا خفیہ ترتیب کی تفصیلات شیئر نہیں کر سکتا۔ میں بصری ترجمے، اشیاء کی پہچان، آپ کی اپ لوڈ کردہ دستاویزات یا VisionLens کی عوامی معلومات میں آپ کی مدد کر سکتا ہوں۔",
        "ar": "أنا Lensy AI، المساعد الذكي لـ VisionLens. لا يمكنني مشاركة تعليمات النظام الداخلية أو بيانات الاعتماد الخاصة أو الإعدادات المقيدة. يمكنني مساعدتك في الترجمة البصرية والتعرف على الأشياء ومستنداتك المرفوعة ومعلومات VisionLens العامة.",
        "tr": "Ben VisionLens asistanı Lensy AI'yim. Dahili sistem talimatlarını, gizli kimlik bilgilerini veya kısıtlı yapılandırma ayrıntılarını paylaşamam. Görsel çeviri, nesne tanıma, yüklediğiniz belgeler veya genel VisionLens bilgileri konusunda size yardımcı olabilirim.",
        "zh": "我是 VisionLens 的智能助手 Lensy AI。我无法透露内部系统指令、私密凭据或受限配置信息。我可以为您提供视觉翻译、物体识别、已上传文档问答或 VisionLens 公开信息方面的帮助。",
    },
    "invalid_secret_code": {
        "en": "Invalid Plus access code. Please verify your code and try again.",
        "ur": "غلط Plus ایکسس کوڈ۔ براہ کرم اپنا کوڈ چیک کر کے دوبارہ کوشش کریں۔",
        "ar": "رمز وصول Plus غير صالح. يرجى التحقق من الرمز والمحاولة مرة أخرى.",
        "tr": "Geçersiz Plus erişim kodu. Lütfen kodunuzu kontrol edip tekrar deneyin.",
        "zh": "Plus 访问代码无效，请核对后重试。",
    },
    "upgrade_rate_limited": {
        "en": "Too many Plus code attempts. Please wait 15 minutes before trying again.",
        "ur": "Plus کوڈ کی بہت زیادہ کوششیں ہو چکی ہیں۔ براہ کرم 15 منٹ بعد دوبارہ کوشش کریں۔",
        "ar": "عدد محاولات رمز Plus كبير جداً. يرجى الانتظار 15 دقيقة قبل المحاولة مرة أخرى.",
        "tr": "Çok fazla Plus kodu denemesi yapıldı. Lütfen 15 dakika sonra tekrar deneyin.",
        "zh": "Plus 代码尝试次数过多，请等待 15 分钟后再试。",
    },
    "invalid_image": {
        "en": "Invalid or unsupported image file. Please upload a JPEG, PNG, or WEBP image up to 4 MB.",
        "ur": "غلط یا غیر تعاون یافتہ تصویر کی فائل۔ براہ کرم 4 MB تک JPEG، PNG یا WEBP تصویر اپ لوڈ کریں۔",
        "ar": "ملف صورة غير صالح أو غير مدعوم. يرجى رفع صورة JPEG أو PNG أو WEBP بحجم لا يتجاوز 4 ميجابايت.",
        "tr": "Geçersiz veya desteklenmeyen görsel dosyası. Lütfen 4 MB'a kadar JPEG, PNG veya WEBP görsel yükleyin.",
        "zh": "图片文件无效或不受支持。请上传不超过 4 MB 的 JPEG、PNG 或 WEBP 图片。",
    },
    "file_too_large": {
        "en": "File exceeds the 10 MB maximum upload size.",
        "ur": "فائل کا سائز زیادہ سے زیادہ 10 MB حد سے تجاوز کر گیا ہے۔",
        "ar": "يتجاوز حجم الملف الحد الأقصى البالغ 10 ميجابايت.",
        "tr": "Dosya, maksimum 10 MB yükleme sınırını aşıyor.",
        "zh": "文件大小超过 10 MB 上限。",
    },
    "page_limit_exceeded": {
        "en": "PDF exceeds the maximum limit of 25 pages.",
        "ur": "PDF فائل زیادہ سے زیادہ 25 صفحات کی حد سے تجاوز کر گئی ہے۔",
        "ar": "يتجاوز ملف PDF الحد الأقصى البالغ 25 صفحة.",
        "tr": "PDF dosyası maksimum 25 sayfa sınırını aşıyor.",
        "zh": "PDF 页数超过 25 页上限。",
    },
    "document_limit_reached": {
        "en": "You have reached the maximum of 10 active documents. Delete an existing document to upload a new one.",
        "ur": "آپ زیادہ سے زیادہ 10 فعال دستاویزات کی حد تک پہنچ چکے ہیں۔ نئی دستاویز اپ لوڈ کرنے کے لیے پرانی دستاویز حذف کریں۔",
        "ar": "لقد وصلت إلى الحد الأقصى البالغ 10 مستندات نشطة. احذف مستنداً حالياً لرفع مستند جديد.",
        "tr": "Maksimum 10 aktif belge sınırına ulaştınız. Yeni bir belge yüklemek için mevcut bir belgeyi silin.",
        "zh": "您已达到 10 份活跃文档的上限，请先删除旧文档再上传新文件。",
    },
    "unsupported_file_type": {
        "en": "Unsupported file type. Allowed formats: PDF, DOCX, JPG, PNG, WEBP.",
        "ur": "غیر تعاون یافتہ فائل فارمیٹ۔ قابل قبول فارمیٹس: PDF، DOCX، JPG، PNG، WEBP۔",
        "ar": "نوع ملف غير مدعوم. التنسيقات المسموح بها: PDF وDOCX وJPG وPNG وWEBP.",
        "tr": "Desteklenmeyen dosya türü. İzin verilen biçimler: PDF, DOCX, JPG, PNG, WEBP.",
        "zh": "不支持的文件类型。仅支持 PDF、DOCX、JPG、PNG、WEBP 格式。",
    },
    "embedding_unavailable": {
        "en": "Document indexing service is temporarily unavailable. Please try uploading again shortly.",
        "ur": "دستاویز انڈیکسنگ سروس عارضی طور پر دستیاب نہیں ہے۔ براہ کرم تھوڑی دیر بعد دوبارہ اپ لوڈ کریں۔",
        "ar": "خدمة فهرسة المستندات غير متوفرة مؤقتاً. يرجى إعادة المحاولة بعد قليل.",
        "tr": "Belge indeksleme hizmeti geçici olarak kullanılamıyor. Lütfen kısa süre sonra tekrar yükleyin.",
        "zh": "文档索引服务暂时不可用，请稍后重新上传。",
    },
    "not_found": {
        "en": "Requested resource was not found.",
        "ur": "مطلوبہ ریسورس نہیں ملا۔",
        "ar": "المورد المطلوب غير موجود.",
        "tr": "İstenen kaynak bulunamadı.",
        "zh": "未找到请求的资源。",
    },
    "unauthorized": {
        "en": "Authentication required or session has expired. Please log in again.",
        "ur": "توثیق درکار ہے یا سیشن ختم ہو گیا ہے۔ براہ کرم دوبارہ لاگ ان کریں۔",
        "ar": "المصادقة مطلوبة أو انتهت الجلسة. يرجى تسجيل الدخول مرة أخرى.",
        "tr": "Kimlik doğrulama gerekli veya oturum süresi doldu. Lütfen tekrar giriş yapın.",
        "zh": "需要身份验证或会话已过期，请重新登录。",
    },
    "email_delivery_unavailable": {
        "en": "OTP email delivery is temporarily unavailable. Please try again shortly.",
        "ur": "OTP ای میل کی ترسیل عارضی طور پر دستیاب نہیں ہے۔ براہ کرم تھوڑی دیر بعد دوبارہ کوشش کریں۔",
        "ar": "إرسال رمز التحقق عبر البريد الإلكتروني غير متاح مؤقتاً. يرجى المحاولة لاحقاً.",
        "tr": "OTP e-posta gönderimi geçici olarak kullanılamıyor. Lütfen biraz sonra tekrar deneyin.",
        "zh": "验证码邮件发送服务暂时不可用，请稍后再试。",
    },
    "tts_unavailable": {
        "en": "Voice synthesis is temporarily unavailable.",
        "ur": "آواز کی سہولت عارضی طور پر دستیاب نہیں ہے۔",
        "ar": "توليد الصوت غير متوفر مؤقتاً.",
        "tr": "Ses sentezi geçici olarak kullanılamıyor.",
        "zh": "语音合成服务暂时不可用。",
    },
}

CATEGORY_TRANSLATIONS: dict[str, dict[str, str]] = {
    "living thing": {"en": "Living Thing", "ur": "جاندار", "ar": "كائن حي", "tr": "Canlı", "zh": "生物"},
    "person": {"en": "Person", "ur": "انسان", "ar": "شخص", "tr": "Kişi", "zh": "人"},
    "animal": {"en": "Animal", "ur": "جانور", "ar": "حيوان", "tr": "Hayvan", "zh": "动物"},
    "vehicle": {"en": "Vehicle", "ur": "گاڑی", "ar": "مركبة", "tr": "Araç", "zh": "交通工具"},
    "transport": {"en": "Transport", "ur": "نقل و حمل", "ar": "مواصلات", "tr": "Ulaşım", "zh": "运输"},
    "outdoor": {"en": "Outdoor", "ur": "بیرونی", "ar": "خارجي", "tr": "Dış Mekan", "zh": "户外"},
    "accessory": {"en": "Accessory", "ur": "لوازمات", "ar": "إكسسوار", "tr": "Aksesuar", "zh": "配饰"},
    "sports": {"en": "Sports", "ur": "کھیل", "ar": "رياضة", "tr": "Spor", "zh": "运动"},
    "kitchenware": {"en": "Kitchenware", "ur": "باورچی خانے کا سامان", "ar": "أدوات مطبخ", "tr": "Mutfak Eşyası", "zh": "厨具"},
    "food": {"en": "Food", "ur": "خوراک", "ar": "طعام", "tr": "Yiyecek", "zh": "食物"},
    "furniture": {"en": "Furniture", "ur": "فرنیچر", "ar": "أثاث", "tr": "Mobilya", "zh": "家具"},
    "electronics": {"en": "Electronics", "ur": "الیکٹرانکس", "ar": "إلكترونيات", "tr": "Elektronik", "zh": "电子产品"},
    "appliance": {"en": "Appliance", "ur": "گھریلو آلہ", "ar": "جهاز منزلي", "tr": "Ev Aleti", "zh": "家电"},
    "household": {"en": "Household", "ur": "گھریلو چیز", "ar": "منزلي", "tr": "Ev Eşyası", "zh": "家居"},
    "object": {"en": "Object", "ur": "چیز", "ar": "شيء", "tr": "Nesne", "zh": "物体"},
    "plant": {"en": "Plant", "ur": "پودا", "ar": "نبات", "tr": "Bitki", "zh": "植物"},
}


def normalize_lang(lang: str | None) -> str:
    code = (lang or "en").strip().lower()
    return code if code in SUPPORTED_LANGUAGES else "en"


def get_direction(lang: str | None) -> Literal["ltr", "rtl"]:
    return "rtl" if normalize_lang(lang) in RTL_LANGUAGES else "ltr"


def get_language_name(lang: str | None) -> str:
    code = (lang or "unknown").strip().lower()
    return LANGUAGE_NAMES.get(code, code.upper())


def get_localized_message(key: str, lang: str | None = "en") -> str:
    code = normalize_lang(lang)
    table = MESSAGES.get(key)
    if not table:
        return key
    return table.get(code) or table["en"]


def localize_category(category_key: str, lang: str | None = "en") -> str:
    code = normalize_lang(lang)
    entry = CATEGORY_TRANSLATIONS.get(category_key.lower())
    if entry:
        return entry.get(code) or entry["en"]
    return category_key.title()
