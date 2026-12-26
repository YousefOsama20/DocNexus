"""Hand-authored bilingual vocabulary for an offline pipeline exercise."""

from services.classification.training.Dataset import Sample

# Five deliberately different layouts. Each unknown family belongs to one layout.
TOPICS = {
    "invoice": (
        "Tax Invoice|Invoice number|Subtotal|VAT|Amount due",
        "فاتورة ضريبية|رقم الفاتورة|المجموع الفرعي|ضريبة القيمة المضافة|المبلغ المستحق",
    ),
    "purchase_order": (
        "Purchase Order|PO number|Supplier|Ship to|Unit price",
        "أمر شراء|رقم أمر الشراء|المورد|الشحن إلى|سعر الوحدة",
    ),
    "receipt": (
        "Receipt|Received from|Cashier|Amount paid|Change due",
        "سند قبض|استلمنا من|أمين الصندوق|المبلغ المدفوع|الباقي",
    ),
    "contract": (
        "Service Agreement|First party|Second party|Effective date|Termination",
        "عقد خدمات|الطرف الأول|الطرف الثاني|تاريخ السريان|فسخ العقد",
    ),
    "quotation": (
        "Quotation|Quote no|Quoted price|Valid until|Delivery time",
        "عرض سعر|رقم العرض|السعر المقترح|صالح حتى|مدة التوريد",
    ),
    "delivery_note": (
        "Delivery Note|Delivery date|Driver|Quantity delivered|Received by",
        "إذن تسليم|تاريخ التسليم|السائق|الكمية المسلمة|توقيع المستلم",
    ),
    "credit_note": (
        "Credit Note|Original invoice|Reason for credit|Credit amount|Refund",
        "إشعار دائن|الفاتورة الأصلية|سبب الإرجاع|المبلغ الدائن|المبلغ المسترد",
    ),
    "bank_statement": (
        "Bank Statement|Account number|Opening balance|Debit|Closing balance",
        "كشف حساب|رقم الحساب|الرصيد الافتتاحي|مدين|الرصيد الختامي",
    ),
    "application_form": (
        "Application Form|Applicant name|Date of birth|National ID|Applicant signature",
        "نموذج طلب|اسم المتقدم|تاريخ الميلاد|رقم الهوية|توقيع مقدم الطلب",
    ),
    "report": (
        "Annual Report|Executive summary|Methodology|Findings|Recommendations",
        "تقرير سنوي|الملخص التنفيذي|المنهجية|النتائج|التوصيات",
    ),
    "correspondence": (
        "Letter|Subject|Dear|Sent|Kind regards",
        "خطاب|الموضوع|السادة|المرسل|مع خالص التحية",
    ),
}
UNKNOWN = [
    ("Boarding pass seat gate", "بطاقة صعود مقعد بوابة"),
    ("Recipe flour milk", "وصفة دقيق حليب"),
    ("Parking permit zone", "تصريح انتظار منطقة"),
    ("Lecture timetable Monday", "جدول محاضرات الاثنين"),
    ("Museum ticket admission", "تذكرة دخول المتحف"),
]


def samples():
    """Generate synthetic classification examples for offline exercises.

    Returns:
        180 samples spanning five layouts, twelve labels and three language variants.
    """
    rows = []
    for i, other in enumerate(UNKNOWN):
        for label, (en, ar) in {**TOPICS, "unknown": other}.items():
            for lang in ("en", "ar", "mixed"):
                a, b = en.split("|"), ar.split("|")
                parts = (
                    a
                    if lang == "en"
                    else b
                    if lang == "ar"
                    else [f"{x} / {y}" for x, y in zip(a, b)]
                )
                if label == "unknown":
                    text = parts[0]
                else:
                    title, x, y, z, w = parts
                    text = [
                        f"{title}\n{x}: 123\n{y}: 500\n{z}: 30",
                        f"{w} 49 | {z} 03 | {y} 46 | {x} 105",
                        f"{title}\n{w}: 794",
                        f"{x} — 678\n{w} — 250",
                        f"{z}: 1\n{title}\n{y} #12",
                    ][i]
                rows.append(
                    Sample(
                        document_id=f"demo-{i}-{label}-{lang}",
                        language=lang,
                        label=label,
                        text=text,
                        template=f"layout-{i}",
                        synthetic=True,
                    )
                )
    return rows
