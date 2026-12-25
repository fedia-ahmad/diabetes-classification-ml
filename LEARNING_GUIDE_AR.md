# دليل مذاكرة المشروع — Diabetes Classification

الهدف مش إننا نرفع كود وخلاص. الهدف إنك تعرفي تشرحي سبب كل قرار في المشروع، وتقدري تعملي نفس الخطوات في أي ML Project جديد.

## 1 — Data Understanding

- افتحي data/diabetes.csv. عندك 768 samples و8 features، وOutcome هو الـtarget.
- 500 label=0 و268 label=1.
- مفيش NaN أصلية، لكن صفر في Glucose وBloodPressure وSkinThickness وInsulin وBMI اتعاملنا معاه كقياس مش متاح؛ Pregnancies=0 قيمة valid.
- اقري diabetes_ml/data.py، وبعدين شغلي python -m diabetes_ml.eda.
- شوفي results/train_feature_profile.csv وeda_overview.png وtrain_distributions.png.

**اختبري نفسك:** ليه مش بنحوّل كل الأصفار إلى NaN؟ وليه ما نعملش imputation على الداتا كلها؟

## 2 — Data Leakage

الكود القديم كان بيعمل RandomOverSampler قبل train_test_split. ممكن نسخة من نفس سجل التدريب تدخل الـtest، فتدي نتيجة أعلى من الحقيقة. كان بيحسب إحصائيات imputation قبل التقسيم.

الإصدار الجديد:
- Split الأول: 614 train و154 test.
- StratifiedKFold خمس مرات على train فقط.
- إحصائيات كل imputer/scaler تتعلم من training fold فقط.
- جربنا class_weight في الـmodels اللي بتدعمه بدل oversampling قبل الفصل.

**اختبري نفسك:** اشرحي الفرق بين fit وtransform وfit_transform. إيه اللي ممكن يحصل لو عملنا fit على الـtest؟

## 3 — Training and Validation

اقري diabetes_ml/models.py، واعرفي الفرق بين 7 models والـDummy baseline.

اقري diabetes_ml/train.py:
- GridSearchCV بيجرب hyperparameters مختلفة.
- كل model بيختار أفضل parameters بناء على ROC-AUC.
- الـSVM هو المختار بمتوسط CV ROC-AUC = 0.8493.
- Logistic Regression قريب جدًا منه (0.8450). ده مش معناه إن الفرق مؤكد إحصائيًا.
- بنقيّم النموذج المختار على test بعد ما خلص اختيار النموذج.

**اختبري نفسك:** ليه الاختيار بناء على أفضل Test Accuracy غلط؟ إيه الفرق بين validation وtest؟

## 4 — Evaluation

اقري diabetes_ml/evaluate.py وresults/test_metrics.json:

- Accuracy = 74.03%.
- Recall = 72.22%.
- Precision = 60.94%.
- F1 = 66.10%.
- ROC-AUC = 0.8096.
- TP=39, TN=75, FP=25, FN=15.

النتيجة القديمة (Random Forest Accuracy = 87%) مش مقارنة عادلة؛ التقييم القديم فيه leakage، والعينة وطريقة المعالجة مختلفين.

**اختبري نفسك:** احسبي الـprecision والـrecall يدويًا من الـconfusion matrix، واشرحي الفرق بين accuracy وROC-AUC.

## 5 — Explainability & Reproducibility

- شوفي permutation_importance.csv. بنخلط عمود واحد ونشوف أثر ده على ROC-AUC.
- النتيجة بتوضح اعتماد النموذج على الـfeatures، مش العلاقة السببية.
- شغلي الاختبارات (7 tests)، وبعدين جربي تحميل الموديل. joblib مخصص لملفات موثوقة من تدريبك فقط.
- شوفي app.py (واجهة اختيارية للنتائج، مش تشخيص طبي).

## 6 — قبل الرفع على GitHub

- [ ] شغلت الـpipeline على جهازي بنفس الخطوات المكتوبة في README.
- [ ] فهمت كل ملف وكل مرحلة.
- [ ] قرأت نتائج CV والـtest وعرفت أفسرها.
- [ ] جربت الواجهة الاختيارية محليًا.
- [ ] راجعت اسم المصدر الفعلي للـdataset وترخيصه (الـCSV مستبعد من Git).
- [ ] وضحت مساهمتي الشخصية وأعضاء فريق الكلية لو كان المشروع جماعي.
- [ ] تأكدت إن .venv وdata/diabetes.csv وملف joblib مش مرفوعين.
- [ ] أضفت وصف وتوبيكس للـRepository.
- [ ] رفعت المشروع بعد المراجعة، من غير ما أقدم المشروع كنظام تشخيص طبي.

اقتراح وصف الـRepository:
Leakage-aware diabetes classification benchmark with seven machine learning models, stratified CV, held-out evaluation and an optional Streamlit dashboard.

Topics: machine-learning, scikit-learn, python, classification, data-science, model-evaluation, streamlit
