# Семантичний пошук наукових статей: arXiv + SPECTER2 + Pinecone

Домашнє завдання з векторних баз даних. Користувач вводить запит звичайною мовою («як навчити машину розпізнавати об'єкти на фото»), система знаходить релевантні статті arXiv, навіть якщо в них немає жодного спільного слова із запитом. Звичайний повнотекстовий пошук у такій ситуації нічого не знайде, тому що працює на збігу слів.

## 1.1. Дані та структура проєкту

Датасет — [arXiv Dataset з Kaggle](https://www.kaggle.com/datasets/Cornell-University/arxiv): метадані статей (заголовок, анотація, автори, рік, категорія). Повний дамп займає ~5.3 ГБ, у завданні використовуються перші 10 000 придатних записів. Скрипт `01_prepare_data.py` читає JSONL потоково, відкидає записи без заголовка чи анотації, дістає рік із дати першої версії статті (а не з `update_date`, який може бути на роки пізніше) і зберігає результат у parquet.

Пайплайн — шість скриптів, які запускаються строго послідовно, кожен спирається на результат попереднього:

| Крок | Скрипт | Результат |
| ---- | ------ | --------- |
| 1 | `01_prepare_data.py` | `data/arxiv_subset.parquet` — 10 000 очищених записів |
| 2 | `02_embed.py` | `embeddings/embeddings.npy` — вектори 768d від SPECTER2 |
| 3 | `03_load_to_pinecone.py` | індекс `arxiv-papers` у Pinecone з метаданими |
| 4 | `04_search.py` | семантичний пошук, фільтри, порівняння метрик |
| 5 | `05_chunking.py` | два індекси чанків: fixed-size та semantic |
| 6 | `06_hybrid_search.py` | BM25 + вектори через RRF |

```text
.
├── .env                    # PINECONE_API_KEY (в .gitignore)
├── requirements.txt
├── data/arxiv_subset.parquet
├── embeddings/embeddings.npy
├── scripts/01_*.py … 06_*.py
└── README.md
```

Запуск: `pip install -r requirements.txt`, покласти ключ Pinecone у `.env`, далі скрипти по черзі з кореня проєкту.

### Вивід скрипту 01_prepare_data.py

```text
Читаємо датасет: 10000it [00:00, 70141.91it/s]

Завантажено статей: 10000

Розподіл за категоріями (топ-10):
category
astro-ph              1838
hep-th                 680
hep-ph                 671
quant-ph               564
gr-qc                  350
cond-mat.mes-hall      307
cond-mat.str-el        292
cond-mat.mtrl-sci      291
cond-mat.stat-mech     271
math.AG                209
Name: count, dtype: int64

Розподіл за роками:
year
2007    10000
Name: count, dtype: int64

Приклад запису:
{'id': '0704.0001', 'title': 'Calculation of prompt diphoton production cross sections at Tevatron and LHC energies', 'abstract': 'A fully differential calculation in perturbative quantum chromodynamics is presented for the production of massive photon pairs at hadron colliders. All next-to-leading order perturbative contributions from quark-antiquark, gluon-(anti)quark, and gluon-gluon subprocesses are included, as well as all-orders resummation of initial-state gluon radiation valid at next-to-next-to-leading logarithmic accuracy. The region of phase space is specified in which the calculation is most reliable. Good agreement is demonstrated with data from the Fermilab Tevatron, and predictions are made for more detailed tests with CDF and DO data. Predictions are shown for distributions of diphoton pairs produced at the energy of the Large Hadron Collider (LHC). Distributions of the diphoton pairs from the decay of a Higgs boson are contrasted with those produced from QCD processes at the LHC, showing that enhanced sensitivity to the signal can be obtained with judicious selection of events.', 'authors': 'Balázs C., Berger E. L., Nadolsky P. M., Yuan C. -P.', 'year': 2007, 'category': 'hep-ph'}

Збережено в data/arxiv_subset.parquet
```

Вивід показує особливість підмножини: усі 10 000 статей — 2007 року (дамп arXiv відсортований хронологічно, бралися перші придатні записи).

## 1.2. Вибір інструментів

### Pinecone проти Qdrant і Chroma

Головна різниця між цими трьома базами — модель розгортання.

Pinecone — хмарний сервіс. Повноцінно розгорнути його на власному сервері не вийде: код закритий, оплата за використання. З іншого боку, не потрібно займатися шардінгом, реплікацією і пам'яттю сервера — це все на стороні Pinecone, індекс однаково працює і на десяти тисячах векторів, і на сотнях мільйонів. Мінуси: залежність від вендора і дані в чужій хмарі.

Qdrant — open source (Apache 2.0), написаний на Rust. Можна запустити локально в Docker, на своєму кластері, або взяти керований Qdrant Cloud. Один із найшвидших серед open source варіантів (HNSW-індекс, квантизація векторів), розвинене фільтрування за payload. Недолік самостійного розгортання — моніторинг, бекапи і масштабування доведеться робити самому.

Chroma — теж Apache 2.0, але це embedded-база: підключається як бібліотека прямо в Python-процес, окремий сервер не потрібен. Для прототипу або локального RAG-пайплайна — найпростіший варіант. На сотнях тисяч векторів і при конкурентному навантаженні починає програвати першим двом.

Вибір за сценаріями:

- **Pinecone** — продакшн без окремої DevOps-команди або великі обсяги даних;
- **Qdrant** — вимога тримати дані у себе (регуляторні обмеження, on-prem) чи складна фільтрація;
- **Chroma** — прототип, ноутбук, пет-проєкт.

### Чому specter2_base, а не all-MiniLM-L6-v2

Різниця не в розмірі моделі, а в тому, на яких даних вона вчилася визначати схожість. З картки [allenai/specter2_base](https://huggingface.co/allenai/specter2_base):

> "SPECTER2 has been trained on over 6M triplets of scientific paper citations"

Задачі, під які модель навчена, у картці перелічені явно: *"Classification, Regression, Proximity (Retrieval), Adhoc Search"* — пошук у нашій роботі відповідає типу Proximity. Під час навчання позитивними парами були статті, пов'язані цитуванням. Для наукового пошуку це підходящий сигнал: якщо роботи цитують одна одну, вони споріднені тематично, навіть коли лексика зовсім різна (стаття про attention і стаття про machine translation можуть не мати спільних термінів). Базова модель — SciBERT, тобто наукова термінологія була в претрейні. Для задач пошуку картка рекомендує proximity-адаптер: *"Encode papers as queries and candidates eg. Link Prediction, Nearest Neighbor Search"*.

all-MiniLM-L6-v2 — універсальна модель, навчена на ~мільярді пар речень із вебу (Reddit, StackExchange тощо). Вона швидша і для загальних текстів її зазвичай достатньо. Але наукових цитат вона не бачила, тому близькі наукові підтеми для неї виглядають однаково схожими. Для пошуку по arXiv це втрата релевантності, яку швидкість не компенсує.

SPECTER2 навчали на конкатенації заголовка й анотації через роздільник, у картці є приклад: `d['title'] + tokenizer.sep_token + (d.get('abstract') or '')`. Тому текст для кодування повинен мати формат `title + " [SEP] " + abstract`, інакше вхід не відповідатиме тому, на чому модель навчалась.

### Метрика схожості: що каже картка і чому це важливо

У картці specter2_base явної рекомендації метрики немає — ні в базовій моделі, ні в proximity-адаптері слова "cosine" чи "dot product" не зустрічаються. Картка вказує лише призначення векторів: nearest neighbor search. Сімейство SPECTER навчалося triplet loss (близькість як відстань в евклідовому просторі), на практиці з цими ембеддингами використовують косинусну схожість.

Раз у картці метрика не вказана, логічний вибір для нормалізованих векторів — cosine. Ембеддинги нормалізуються до одиничної довжини, у такому випадку cosine і dot product дають однаковий скор, а L2 — те саме ранжування. Індекс створюється з `metric="cosine"`.

Метрика задається при створенні індексу і потім не змінюється: щоб її поміняти, індекс доведеться створити заново і перезалити всі вектори. Якщо метрика підібрана неправильно (наприклад, euclidean для ненормалізованих векторів), скор починає залежати від довжини вектора, і результати пошуку виходять гіршими, хоча помилок ніде не видно.

## 1.3. Отримання ембеддингів

### Чому для нормалізованих ембеддингів косинусна схожість еквівалентна скалярному добутку

Косинусна схожість за означенням — це скалярний добуток, поділений на добуток довжин векторів:

```text
cos(a, b) = (a · b) / (‖a‖ · ‖b‖)
```

Нормалізація (`normalize_embeddings=True`) ділить кожен вектор на його довжину, після чого ‖a‖ = ‖b‖ = 1. Знаменник перетворюється на одиницю, і формула вироджується:

```text
cos(a, b) = (a · b) / (1 · 1) = a · b
```

Тобто для одиничних векторів це не «схожі метрики», а одна й та сама величина — числа збігаються точно, а не лише порядок ранжування. Геометрично: у нормалізованих векторів вся інформація в напрямку, довжина у всіх однакова, тому порівняння зводиться до кута між векторами, а косинус кута для одиничних векторів і є їхнім скалярним добутком.

Практична користь: dot product обчислювати дешевше (не потрібно рахувати норми і ділити), тому векторні бази на нормалізованих ембеддингах фактично рахують саме його, як би метрика не називалася в налаштуваннях.

### Вивід скрипту 02_embed.py

```text
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.
Batches: 100%|████████████████████████████████████████| 157/157 [03:36<00:00,  1.38s/it]
Оброблено текстів: 10000
Розмірність ембеддингів: 768
Норма першого ембеддингу: 1.000000
Збережено в embeddings/embeddings.npy
```

## Частина 2 — Завантаження даних і метадані

Скрипт `03_load_to_pinecone.py` створює serverless-індекс `arxiv-papers` (dimension=768, metric=cosine, AWS us-east-1), якщо його ще немає, і заливає вектори батчами по 200 з метаданими: `arxiv_id`, `title`, `abstract` (до 500 символів), `authors` (до 200 символів), `year`, `category`.

Abstract у метаданих обрізається, тому що Pinecone обмежує сумарний розмір метаданих одного вектора 40 KB. Повний текст анотації зберігається в parquet-файлі і дістається за id вже після пошуку — індексу для ранжування повний текст не потрібен, він порівнює вектори.

### Вивід скрипту 03_load_to_pinecone.py

```text
Завантаження в Pinecone: 100%|████████████████████████████| 50/50 [03:09<00:00,  3.78s/it]
Векторів в індексі: 10000
```

50 батчів по 200 записів — усі 10 000 векторів завантажені, лічильник індексу збігається з розміром датасету.

## Частина 3 — Пошукові запити

### Пошук з фільтрацією: порівняння прикладів A і B

Приклад A (запит "reinforcement learning", фільтр `category = cs.LG` і `year >= 2021`) не повернув нічого. Причина в даних, а не в пошуку: підмножина будувалася з перших 10 000 записів дампу arXiv, а дамп відсортований хронологічно, тому всі статті в індексі — 2007 року. Записів новіших за 2007 не існує, і умова `year >= 2021` не виконується для жодного вектора. Категорія cs.LG в підмножині теж майже порожня — у 2007 машинне навчання ще не було масовою темою arXiv. Фільтр при цьому відпрацював коректно: порожня відповідь на умову, якій не відповідає жоден документ, — правильний результат.

Приклад B (той самий запит, фільтр `year < 2015`) повернув повноцінний топ-5, бо під умову потрапляє весь корпус. Видача показова в іншому сенсі: справжніх статей по reinforcement learning у підмножині 2007 року немає, тому модель повертає найближче з наявного — мультиагентне моделювання і теорію ігор (cs.MA), еволюційні embedded-системи (cs.NE), моделі винагороди агентів на ринку. Це типова поведінка семантичного пошуку: він завжди повертає top-k найближчих векторів, навіть якщо абсолютна релевантність невисока. Скор при цьому залишається в районі 0.80–0.84 і сам по собі не сигналізує «в корпусі немає того, що ви шукаєте».

Висновок із порівняння: фільтри за метаданими працюють як жорстке відсікання (спочатку умова, потім векторна близькість серед того, що лишилося), і якість відповіді впирається в склад корпусу. Для запитів про сучасні теми на підмножині 2007 року семантичний пошук чесно знаходить «найменш далекі» документи.

### Вивід скрипту 04_search.py

```text
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.

=== Семантичний пошук: "teaching machines to recognize objects in pictures" ===
  1. Назва:     Capturing knots in polymers
     Категорія: cond-mat.soft
     Рік:       2007
     Score:     0.8288
     Абстракт:  This paper visualizes a knot reduction algorithm...

  2. Назва:     Symbolic sensors : one solution to the numerical-symbolic interface
     Категорія: physics.ins-det
     Рік:       2007
     Score:     0.8263
     Абстракт:  This paper introduces the concept of symbolic sensor as an extension of the smart sensor one. Then, the links between the physical world and the symbolic one are introduced. The cr...

  3. Назва:     The Mathematics
     Категорія: math.HO
     Рік:       2007
     Score:     0.8256
     Абстракт:  This is an essay that considering the knowledge structure and language of a different nature, attempts to build on an explanation of the object of study and characteristics of the ...

  4. Назва:     Modeling the field of laser welding melt pool by RBFNN
     Категорія: physics.comp-ph
     Рік:       2007
     Score:     0.8170
     Абстракт:  Efficient control of a laser welding process requires the reliable prediction of process behavior. A statistical method of field modeling, based on normalized RBFNN, can be success...

  5. Назва:     Why should anyone care about computing with anyons?
     Категорія: quant-ph
     Рік:       2007
     Score:     0.8146
     Абстракт:  In this article we present a pedagogical introduction of the main ideas and recent advances in the area of topological quantum computation. We give an overview of the concept of an...


=== Фільтр A: "reinforcement learning", category=cs.LG, year >= 2021 ===
  Нічого не знайдено.

=== Фільтр B: "reinforcement learning", year < 2015 ===
  1. Назва:     Multi-Agent Modeling Using Intelligent Agents in the Game of Lerpa
     Категорія: cs.MA
     Рік:       2007
     Score:     0.8445
     Абстракт:  Game theory has many limitations implicit in its application. By utilizing multiagent modeling, it is possible to solve a number of problems that are unsolvable using traditional g...

  2. Назва:     Introduction to Phase Transitions in Random Optimization Problems
     Категорія: cond-mat.stat-mech
     Рік:       2007
     Score:     0.8194
     Абстракт:  Notes of the lectures delivered in Les Houches during the Summer School on Complex Systems (July 2006)....

  3. Назва:     Architecture for Pseudo Acausal Evolvable Embedded Systems
     Категорія: cs.NE
     Рік:       2007
     Score:     0.8102
     Абстракт:  Advances in semiconductor technology are contributing to the increasing complexity in the design of embedded systems. Architectures with novel techniques such as evolvable nature a...

  4. Назва:     Why only few are so successful ?
     Категорія: physics.pop-ph
     Рік:       2007
     Score:     0.8010
     Абстракт:  In many professons employees are rewarded according to their relative performance. Corresponding economy can be modeled by taking $N$ independent agents who gain from the market wi...

  5. Назва:     Opinion Dynamics and Sociophysics
     Категорія: physics.soc-ph
     Рік:       2007
     Score:     0.7993
     Абстракт:  No abstract given. Contents: I. Definition and Introduction II. Schelling Model III. Opinion Dynamics IV. Languages, Hierarchies and Football V. Future Directions...


=== Локальні метрики для запиту: "teaching machines to recognize objects in pictures" ===

  Топ-5 за cosine similarity:
  1. Назва:     Capturing knots in polymers
     Категорія: cond-mat.soft
     Рік:       2007
     Score:     0.8294
     Абстракт:  This paper visualizes a knot reduction algorithm...

  2. Назва:     Symbolic sensors : one solution to the numerical-symbolic interface
     Категорія: physics.ins-det
     Рік:       2007
     Score:     0.8260
     Абстракт:  This paper introduces the concept of symbolic sensor as an extension of the smart sensor one. Then, the links between the physical world and the symbolic one are introduced. The cr...

  3. Назва:     The Mathematics
     Категорія: math.HO
     Рік:       2007
     Score:     0.8254
     Абстракт:  This is an essay that considering the knowledge structure and language of a different nature, attempts to build on an explanation of the object of study and characteristics of the ...

  4. Назва:     Modeling the field of laser welding melt pool by RBFNN
     Категорія: physics.comp-ph
     Рік:       2007
     Score:     0.8181
     Абстракт:  Efficient control of a laser welding process requires the reliable prediction of process behavior. A statistical method of field modeling, based on normalized RBFNN, can be success...

  5. Назва:     Python for Education: Computational Methods for Nonlinear Systems
     Категорія: nlin.CD
     Рік:       2007
     Score:     0.8142
     Абстракт:  We describe a novel, interdisciplinary, computational methods course that uses Python and associated numerical and visualization libraries to enable students to implement simulatio...


  Топ-5 за dot product:
  1. Назва:     Capturing knots in polymers
     Категорія: cond-mat.soft
     Рік:       2007
     Score:     0.8294
     Абстракт:  This paper visualizes a knot reduction algorithm...

  2. Назва:     Symbolic sensors : one solution to the numerical-symbolic interface
     Категорія: physics.ins-det
     Рік:       2007
     Score:     0.8260
     Абстракт:  This paper introduces the concept of symbolic sensor as an extension of the smart sensor one. Then, the links between the physical world and the symbolic one are introduced. The cr...

  3. Назва:     The Mathematics
     Категорія: math.HO
     Рік:       2007
     Score:     0.8254
     Абстракт:  This is an essay that considering the knowledge structure and language of a different nature, attempts to build on an explanation of the object of study and characteristics of the ...

  4. Назва:     Modeling the field of laser welding melt pool by RBFNN
     Категорія: physics.comp-ph
     Рік:       2007
     Score:     0.8181
     Абстракт:  Efficient control of a laser welding process requires the reliable prediction of process behavior. A statistical method of field modeling, based on normalized RBFNN, can be success...

  5. Назва:     Python for Education: Computational Methods for Nonlinear Systems
     Категорія: nlin.CD
     Рік:       2007
     Score:     0.8142
     Абстракт:  We describe a novel, interdisciplinary, computational methods course that uses Python and associated numerical and visualization libraries to enable students to implement simulatio...


  Топ-5 за L2 distance:
  1. Назва:     Capturing knots in polymers
     Категорія: cond-mat.soft
     Рік:       2007
     Score:     0.5842
     Абстракт:  This paper visualizes a knot reduction algorithm...

  2. Назва:     Symbolic sensors : one solution to the numerical-symbolic interface
     Категорія: physics.ins-det
     Рік:       2007
     Score:     0.5899
     Абстракт:  This paper introduces the concept of symbolic sensor as an extension of the smart sensor one. Then, the links between the physical world and the symbolic one are introduced. The cr...

  3. Назва:     The Mathematics
     Категорія: math.HO
     Рік:       2007
     Score:     0.5910
     Абстракт:  This is an essay that considering the knowledge structure and language of a different nature, attempts to build on an explanation of the object of study and characteristics of the ...

  4. Назва:     Modeling the field of laser welding melt pool by RBFNN
     Категорія: physics.comp-ph
     Рік:       2007
     Score:     0.6032
     Абстракт:  Efficient control of a laser welding process requires the reliable prediction of process behavior. A statistical method of field modeling, based on normalized RBFNN, can be success...

  5. Назва:     Python for Education: Computational Methods for Nonlinear Systems
     Категорія: nlin.CD
     Рік:       2007
     Score:     0.6095
     Абстракт:  We describe a novel, interdisciplinary, computational methods course that uses Python and associated numerical and visualization libraries to enable students to implement simulatio...
```

### Чи збігаються топ-5 для cosine і dot product і чому?

Збігаються повністю — і порядок, і самі значення скорів (наприклад, перший результат в обох випадках 0.8294). Це прямий наслідок нормалізації: для векторів одиничної довжини cosine і dot product — одна й та сама величина (виведення у розділі 1.3). Різниці немає навіть у молодших розрядах, бо обчислення відрізняються лише діленням на добуток норм, який дорівнює одиниці.

### Чи відрізняються результати для L2 і чому?

Порядок статей той самий, відрізняються лише числа: замість схожості 0.8294 — відстань 0.5842, і сортування йде за зростанням (менше = ближче). Це теж закономірно: для одиничних векторів квадрат евклідової відстані виражається через косинус

```text
‖a − b‖² = ‖a‖² + ‖b‖² − 2(a · b) = 2 − 2·cos(a, b)
```

тобто L2 — монотонне спадне перетворення косинусної схожості, і ранжування воно не змінює. Перевірка на першому результаті: 2 − 2·0.8294 = 0.3412, √0.3412 ≈ 0.584 — збігається з виведеним скором.

Окреме спостереження: топ-5 у Pinecone і топ-5 на локальних ембеддингах трохи розійшлися на останній позиції (у Pinecone п'ятою стала стаття про топологічні квантові обчислення, локально — про Python в освіті; скори 0.8146 проти 0.8142). Локальний перебір рахує точну схожість з усіма 10 000 векторами, а Pinecone використовує наближений пошук (ANN), тому на майже однакових скорах сусідні позиції можуть мінятися місцями. Для перших позицій з помітним відривом розбіжностей немає.

### Що сталося б, якби ембеддинги не були нормалізовані?

Три метрики перестали б бути еквівалентними і давали б різні топ-5. Dot product почав би залежати від довжини вектора: `a · b = ‖a‖·‖b‖·cos(θ)`, тож документи з довшими ембеддингами отримували б більший скор незалежно від змісту — ранжування систематично зсувалося б на їхню користь. L2 реагувала б і на кут, і на різницю довжин, тобто давала б третій варіант порядку. Незмінним залишився б тільки cosine, який за означенням ігнорує довжини. Крім того, зламалась би відповідність з індексом Pinecone: індекс створений з `metric="cosine"` під нормалізовані вектори, і якби запит кодувався без нормалізації, скори в відповіді перестали б збігатися з локальними обчисленнями dot product.

## Частина 4 — Chunking

Скрипт `05_chunking.py` відбирає 30 статей із найдовшими анотаціями (299–338 слів), розбиває їх двома стратегіями і заливає чанки в окремі індекси:

- **fixed-size** — вікно 60 слів із перекриттям 10 слів, зсув на 50 слів; речення можуть різатися посередині;
- **semantic** — текст ділиться на речення, речення набираються в чанк до ліміту 60 слів; речення не розрізаються, чанки виходять різної довжини.

На тих самих 30 статтях fixed дав 190 чанків, semantic — 205. Тестових запити три: перші два («dark matter distribution in galaxy clusters», «gamma-ray burst afterglow emission») влучають у теми відібраних статей, третій («neural networks for prediction») свідомо взятий поза корпусом — щоб показати, як поводиться top-k пошук, коли релевантних документів немає взагалі.

### Вивід скрипту 05_chunking.py

```text
Відібрано статей: 30, довжина анотацій: 299-338 слів

Перекриття fixed-чанків (10 слів) на прикладі статті "The SN 1987A Link to Gamma-Ray Bursts...":
  кінець чанка #0:   ...near day 10 indicates particles from the BJ hitting the
  початок чанка #1:  near day 10 indicates particles from the BJ hitting the...
Завантаження fixed: 100%|████████████████| 2/2 [00:05<00:00,  2.53s/it]
Стратегія fixed: 190 чанків
Завантаження semantic: 100%|████████████████| 3/3 [00:05<00:00,  1.85s/it]
Стратегія semantic: 205 чанків

=== Запит: "dark matter distribution in galaxy clusters" ===

  --- Топ-5 (fixed chunks) ---
  1. Стаття:    Dark matter in the Milky Way, II. the HI gas distribution as a tracer of the gravitational potential
     Чанк #0, score=0.8482
     Текст:     Context. Gas within a galaxy is forced to establish pressure balance against gravitational forces. The shape of an unperturbed gaseous disk can be used to constrain dark matter models. Aims. We derive the 3-D HI volume density distribution for the Milky Way out to a galactocentric radius of 40 kpc and a height of 20 kpc to constrain the Galactic

  2. Стаття:    Dark matter in the Milky Way, II. the HI gas distribution as a tracer of the gravitational potential
     Чанк #1, score=0.8428
     Текст:     and a height of 20 kpc to constrain the Galactic mass distribution. Methods. We used the Leiden/Argentine/Bonn all sky 21-cm line survey. The transformation from brightness temperatures to densities depends on the rotation curve. We explored several models, reflecting different dark matter distributions. Each of these models was set up to solve the combined Poisson-Boltzmann equation in a self-consistent way

  3. Стаття:    The Evolution of Dark Matter Halo Properties in Clusters, Filaments, Sheets and Voids
     Чанк #6, score=0.8379
     Текст:     either begins to affect, or reverses, the properties of dark matter haloes.

  4. Стаття:    Distribution of the very first PopIII stars and their relation to bright z~6 quasars
     Чанк #1, score=0.8310
     Текст:     the seeds planted by the first intermediate massive black holes created in the universe. This question involves a dynamical range of 10^13 in mass and we address it by combining N-body simulations of structure formation to identify the most massive halos at z~6 with a Monte Carlo method based on linear theory to obtain the location and formation times of

  5. Стаття:    The Evolution of Dark Matter Halo Properties in Clusters, Filaments, Sheets and Voids
     Чанк #0, score=0.8271
     Текст:     We use a series of N-body simulations of the LCDM cosmology to investigate the redshift evolution since z=1 of the properties and alignment with the large-scale structure of haloes in clusters, filaments, sheets and voids. We find that: (i) Once a rescaling of the halo mass with M*, the mass scale collapsing at redshift z, is performed, there is no


  --- Топ-5 (semantic chunks) ---
  1. Стаття:    The Evolution of Dark Matter Halo Properties in Clusters, Filaments, Sheets and Voids
     Чанк #0, score=0.8529
     Текст:     We use a series of N-body simulations of the LCDM cosmology to investigate the redshift evolution since z=1 of the properties and alignment with the large-scale structure of haloes in clusters, filaments, sheets and voids.

  2. Стаття:    Distribution of the very first PopIII stars and their relation to bright z~6 quasars
     Чанк #0, score=0.8520
     Текст:     We discuss the link between dark matter halos hosting the first PopIII stars and the rare, massive, halos that are generally considered to host bright quasars at high redshift z~6.

  3. Стаття:    Distribution of the very first PopIII stars and their relation to bright z~6 quasars
     Чанк #2, score=0.8376
     Текст:     This question involves a dynamical range of 10^13 in mass and we address it by combining N-body simulations of structure formation to identify the most massive halos at z~6 with a Monte Carlo method based on linear theory to obtain the location and formation times of the first light halos within the whole simulation box.

  4. Стаття:    Dark matter in the Milky Way, II. the HI gas distribution as a tracer of the gravitational potential
     Чанк #0, score=0.8300
     Текст:     Context. Gas within a galaxy is forced to establish pressure balance against gravitational forces. The shape of an unperturbed gaseous disk can be used to constrain dark matter models. Aims.

  5. Стаття:    Dark matter in the Milky Way, II. the HI gas distribution as a tracer of the gravitational potential
     Чанк #6, score=0.8292
     Текст:     The fact that the majority of the dark matter in the Milky Way for $R \la 40$ kpc can be successfully modeled by a self-gravitating isothermal disk raises the question of whether this massive disk may have been caused by similar merger events in the past.


=== Запит: "gamma-ray burst afterglow emission" ===

  --- Топ-5 (fixed chunks) ---
  1. Стаття:    High energy afterglows and flares from Gamma-Ray Burst by Inverse Compton emission
     Чанк #1, score=0.8485
     Текст:     the case of a short duration central engine. We then investigate the case of ES by a long duration central engine, or delayed external shock (DES), a model that can account for some of the flares observed in GRB X-ray light curves. We present model predictions, in particular in terms of GeV vs X-ray behavior, and compare them with other

  2. Стаття:    High energy afterglows and flares from Gamma-Ray Burst by Inverse Compton emission
     Чанк #2, score=0.8434
     Текст:     of GeV vs X-ray behavior, and compare them with other models proposed to explain the origin of flares. We find that if most of the emission occurs when the fireball is in the fast cooling regime, then a substantial GeV emission is expected both for a short (standard ES) and a long (DES) duration central engine activity. In particular, in

  3. Стаття:    High energy afterglows and flares from Gamma-Ray Burst by Inverse Compton emission
     Чанк #3, score=0.8383
     Текст:     a long (DES) duration central engine activity. In particular, in the context of standard ES we are able to account for the delayed emission observed in GRB940217. In the case of DES, we find that IC scattering of X-ray flare photons can produce high energy flares in the GeV band, which can be detected by GLAST. The detectability of high

  4. Стаття:    The SN 1987A Link to Gamma-Ray Bursts
     Чанк #3, score=0.8308
     Текст:     through the CE of Sk -69 202, it is likely that the BJ would have caused a full, long-soft gamma-ray burst (lGRB) upon hitting the PE, thus DD can produce lGRBs. The typical 0.5 deg collimation of a GRB, over the 22 lt-d from SN 1987A to its PE, produces ~100 s of delay, MATCHING the observed delay of the

  5. Стаття:    Swift observations of GRB 060614: an anomalous burst with a well behaved afterglow
     Чанк #5, score=0.8293
     Текст:     exits it at about 500s after the trigger. The average Ep of the burst is likely < 24 keV but larger than 8 keV. The initial peak observed by BAT is however distinctly harder than the rest with Ep ~300 keV as measured by Konus Wind. Considering the time-averaged spectral properties, GRB 060614 is consistent with the Eiso-Ep_rest, Egamma-Ep_rest, and


  --- Топ-5 (semantic chunks) ---
  1. Стаття:    High energy afterglows and flares from Gamma-Ray Burst by Inverse Compton emission
     Чанк #1, score=0.8510
     Текст:     We then investigate the case of ES by a long duration central engine, or delayed external shock (DES), a model that can account for some of the flares observed in GRB X-ray light curves. We present model predictions, in particular in terms of GeV vs X-ray behavior, and compare them with other models proposed to explain the origin of flares.

  2. Стаття:    The SN 1987A Link to Gamma-Ray Bursts
     Чанк #3, score=0.8470
     Текст:     Without having to blast through the CE of Sk -69 202, it is likely that the BJ would have caused a full, long-soft gamma-ray burst (lGRB) upon hitting the PE, thus DD can produce lGRBs.

  3. Стаття:    Swift observations of GRB 060614: an anomalous burst with a well behaved afterglow
     Чанк #1, score=0.8442
     Текст:     We show that the burst presents standard optical, UV and X-ray afterglows. An achromatic break is observed simultaneously in optical and X-rays, at a time consistent with the break in the R-band light curve measured by the VLT.

  4. Стаття:    Swift observations of GRB 060614: an anomalous burst with a well behaved afterglow
     Чанк #4, score=0.8409
     Текст:     The early X-ray light curve is well interpreted as the X-ray counterpart of the burst extended emission. Spectral analysis of BAT/XRT data in the 80s overlap time show that the Ep of the burst has decreased to as low as 8keV at the beginning of the XRT observation.

  5. Стаття:    Swift observations of GRB 060614: an anomalous burst with a well behaved afterglow
     Чанк #2, score=0.8278
     Текст:     The achromatic behaviour and the consistent post-break decay slopes make GRB 060614 one of the best examples of a jet break for a Swift burst. The optical, UV and X-rays afterglow light curves have also an earlier break at ~30 ks.


=== Запит: "neural networks for prediction" ===

  --- Топ-5 (fixed chunks) ---
  1. Стаття:    An Imaging Survey for Extrasolar Planets around 45 Close, Young Stars with SDI at the VLT and MMT
     Чанк #6, score=0.7694
     Текст:     out to a distance of 45 AU (further model assumptions discussed within).

  2. Стаття:    Geochemistry of U and Th and its Influence on the Origin and Evolution of the Crust of Earth and the Biological Evolution
     Чанк #5, score=0.7630
     Текст:     explain some problems in the tectonics of Earth and evolution, bio-evolution, and planetary dynamics through U and Th geochemistry. We believe that a comprehensive exploration on energy sources and their evolution is a good way to build bridges between different disciplines of science in order to better understand the Earth and planets.

  3. Стаття:    Geochemistry of U and Th and its Influence on the Origin and Evolution of the Crust of Earth and the Biological Evolution
     Чанк #4, score=0.7587
     Текст:     Th in EZ on the development and evolution of life on Earth. We propose that since the Earth and planets were born in a united solar system, there should be some common mechanisms to create the similarities and differences between them. We have tried to develop an integrated view to explain some problems in the tectonics of Earth and evolution,

  4. Стаття:    Distribution of the very first PopIII stars and their relation to bright z~6 quasars
     Чанк #1, score=0.7573
     Текст:     the seeds planted by the first intermediate massive black holes created in the universe. This question involves a dynamical range of 10^13 in mass and we address it by combining N-body simulations of structure formation to identify the most massive halos at z~6 with a Monte Carlo method based on linear theory to obtain the location and formation times of

  5. Стаття:    Dark matter in the Milky Way, II. the HI gas distribution as a tracer of the gravitational potential
     Чанк #1, score=0.7545
     Текст:     and a height of 20 kpc to constrain the Galactic mass distribution. Methods. We used the Leiden/Argentine/Bonn all sky 21-cm line survey. The transformation from brightness temperatures to densities depends on the rotation curve. We explored several models, reflecting different dark matter distributions. Each of these models was set up to solve the combined Poisson-Boltzmann equation in a self-consistent way


  --- Топ-5 (semantic chunks) ---
  1. Стаття:    Evolution of Magnetic Fields in Stars Across the Upper Main Sequence: II. Observed distribution of the magnetic field geometry
     Чанк #6, score=0.7762
     Текст:     However, the predominance of high values of beta at advanced ages in these stars is notable.

  2. Стаття:    Sensitivity of solar off-limb line profiles to electron density stratification and the velocity distribution anisotropy
     Чанк #6, score=0.7751
     Текст:     a temperature anisotropy) is not so clear cut as previous investigations of UVCS data suggested. ...

  3. Стаття:    The Color Magnitude Distribution of Field Galaxies to z~3: the evolution and modeling of the blue sequence
     Чанк #3, score=0.7685
     Текст:     We explore sets of star formation histories to study the constraints placed by the shape of the scatter at z=2-3. One particular set of models, episodic star formation, reproduces the detailed properties very well.

  4. Стаття:    Geochemistry of U and Th and its Influence on the Origin and Evolution of the Crust of Earth and the Biological Evolution
     Чанк #4, score=0.7662
     Текст:     We propose that since the Earth and planets were born in a united solar system, there should be some common mechanisms to create the similarities and differences between them. We have tried to develop an integrated view to explain some problems in the tectonics of Earth and evolution, bio-evolution, and planetary dynamics through U and Th geochemistry.

  5. Стаття:    Probing Inward Motions in Starless Cores Using The HCN J = 1-0 Hyperfine Transitions : A Pointing Survey Toward Central Regions
     Чанк #4, score=0.7649
     Текст:     Moreover the dV values obtained from different HCN hyperfine lines for each source are nearly similar. These may mean that most of starless cores are in similar kinematic states across the layers of the cores.
```

### Яка стратегія дає більш осмислені чанки?

Semantic. Це видно неозброєним оком у виводі: semantic-чанки — завершені речення, які читаються самостійно («We discuss the link between dark matter halos hosting the first PopIII stars...»), тоді як fixed-чанки часто починаються з середини фрази — «and a height of 20 kpc to constrain the Galactic mass distribution» — і без сусіднього чанка їхній зміст неповний. На скорах різниця теж помітна, хоч і невелика: за обома «влучними» запитами перше місце semantic вище за перше місце fixed (0.8529 проти 0.8482 і 0.8510 проти 0.8485). Ціна semantic-підходу — нерівномірність: чанки виходять від одного короткого речення до повних 60 слів, і дуже короткі чанки поводяться гірше.

### Чи є випадки розрізаних речень і як це впливає на ембеддинги?

У fixed-стратегії — постійно, це видно в кожному другому чанку виводу: межа проходить по слову, і речення розпадається на два фрагменти без урахування синтаксису. Вплив на ембеддинги подвійний. По-перше, обрізаний фрагмент втрачає контекст: «and a height of 20 kpc to constrain the Galactic» окремо від початку речення — набір слів без підмета, і модель кодує саме цей набір. По-друге, хвостові чанки виходять короткими, а короткий текст дає розмитий ембеддинг, який виявляється «недалеко від усього»: у запиті про нейромережі перший результат fixed — 12-слівний хвіст статті про пошук екзопланет (score 0.7694), який не має жодного стосунку до запиту. Semantic-стратегія розрізаних речень не має за побудовою, але короткі хвостові чанки трапляються і в неї (останнє речення анотації, що не влізло в попередній чанк) — з тим самим ефектом розмитості.

### Як розмір overlap впливає на кількість чанків і покриття тексту?

Кількісно: крок вікна дорівнює `size − overlap`, тож кількість чанків на текст із N слів — приблизно `N / (size − overlap)`. Для анотації в 320 слів при вікні 60: без перекриття — 6 чанків, з перекриттям 10 — 7 (крок 50), з перекриттям 30 — 11 (крок 30). Тобто overlap 10 із 60 слів здорожчує індекс приблизно на 15–20 %, а overlap у половину вікна — майже вдвічі.

Покриття: без перекриття фраза, що потрапила на межу вікон, розрізається і не існує цілою в жодному чанку — запит по цій фразі не знайде жодного повного збігу. Перекриття гарантує, що слова біля межі присутні у двох сусідніх чанках, і хоча б в одному з них фраза має шанс зберегтися цілою. Зворотний бік видно у виводі: чанки #0 і #1 однієї статті обидва потрапили в топ-5 за одним запитом — перекриття робить сусідні чанки схожими, і вони дублюють один одного у видачі, витісняючи інші документи. Тому overlap — компроміс: занадто малий не захищає межі, занадто великий роздуває індекс і засмічує видачу майже однаковими фрагментами.

## Частина 5 — Гібридний пошук

Скрипт `06_hybrid_search.py` будує локальний BM25-індекс по заголовках і анотаціях усіх 10 000 статей, виконує векторний пошук через Pinecone і об'єднує обидва ранжування через Reciprocal Rank Fusion: кожен документ отримує скор `sum(1/(k + rank))` за всіма списками, k = 60. Обидва методи повертають топ-10, щоб RRF мав що переранжовувати, друкується топ-5.

### Вивід скрипту 06_hybrid_search.py

```text
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.
BM25-індекс побудовано: 10000 документів

======================================================================
=== Запит (точний термін): "BERT fine-tuning" ===

--- Топ-5 BM25 ---
  1. Назва:     A New Measure of Fine Tuning
     Категорія: hep-ph, рік: 2007
     BM25: 19.1485

  2. Назва:     The NMSSM Solution to the Fine-Tuning Problem, Precision Electroweak Constraints and the Largest LEP Higgs Event Excess
     Категорія: hep-ph, рік: 2007
     BM25: 17.5338

  3. Назва:     Fine-Tuning in Brane-antibrane Inflation
     Категорія: hep-th, рік: 2007
     BM25: 16.7417

  4. Назва:     Natural SUSY Dark Matter: A Window on the GUT Scale
     Категорія: hep-ph, рік: 2007
     BM25: 13.4309

  5. Назва:     Conformal dynamics in gauge theories via non-perturbative renormalization group
     Категорія: hep-ph, рік: 2007
     BM25: 12.4601

--- Топ-5 векторний (Pinecone) ---
  1. Назва:     Misere quotients for impartial games: Supplementary material
     Категорія: math.CO, рік: 2007
     cosine: 0.8645

  2. Назва:     Introduction to Phase Transitions in Random Optimization Problems
     Категорія: cond-mat.stat-mech, рік: 2007
     cosine: 0.8533

  3. Назва:     Abstract Convexity and Cone-Vexing Abstractions
     Категорія: math.FA, рік: 2007
     cosine: 0.8500

  4. Назва:     The Compositions of the Differential Operations and Gateaux Directional Derivative
     Категорія: math.CO, рік: 2007
     cosine: 0.8481

  5. Назва:     Experimental local realism tests without fair sampling assumption
     Категорія: quant-ph, рік: 2007
     cosine: 0.8473

--- Топ-5 гібридний (RRF, k=60) ---
  1. Назва:     A New Measure of Fine Tuning
     Категорія: hep-ph, рік: 2007
     RRF: 0.0164

  2. Назва:     Misere quotients for impartial games: Supplementary material
     Категорія: math.CO, рік: 2007
     RRF: 0.0164

  3. Назва:     The NMSSM Solution to the Fine-Tuning Problem, Precision Electroweak Constraints and the Largest LEP Higgs Event Excess
     Категорія: hep-ph, рік: 2007
     RRF: 0.0161

  4. Назва:     Introduction to Phase Transitions in Random Optimization Problems
     Категорія: cond-mat.stat-mech, рік: 2007
     RRF: 0.0161

  5. Назва:     Fine-Tuning in Brane-antibrane Inflation
     Категорія: hep-th, рік: 2007
     RRF: 0.0159


======================================================================
=== Запит (ім'я автора): "Yann LeCun convolutional networks" ===

--- Топ-5 BM25 ---
  1. Назва:     On Punctured Pragmatic Space-Time Codes in Block Fading Channel
     Категорія: cs.IT, рік: 2007
     BM25: 13.5079

  2. Назва:     Trellis-Coded Quantization Based on Maximum-Hamming-Distance Binary Codes
     Категорія: cs.IT, рік: 2007
     BM25: 13.1797

  3. Назва:     Response of degree-correlated scale-free networks to stimuli
     Категорія: cond-mat.dis-nn, рік: 2007
     BM25: 8.1042

  4. Назва:     Optimization in Gradient Networks
     Категорія: cond-mat.stat-mech, рік: 2007
     BM25: 7.9658

  5. Назва:     Simulation of Robustness against Lesions of Cortical Networks
     Категорія: q-bio.NC, рік: 2007
     BM25: 7.7701

--- Топ-5 векторний (Pinecone) ---
  1. Назва:     Multilayer Perceptron with Functional Inputs: an Inverse Regression Approach
     Категорія: math.ST, рік: 2007
     cosine: 0.8479

  2. Назва:     The Netsukuku network topology
     Категорія: cs.NI, рік: 2007
     cosine: 0.8431

  3. Назва:     The Compositions of the Differential Operations and Gateaux Directional Derivative
     Категорія: math.CO, рік: 2007
     cosine: 0.8429

  4. Назва:     Modeling the field of laser welding melt pool by RBFNN
     Категорія: physics.comp-ph, рік: 2007
     cosine: 0.8346

  5. Назва:     Adaptive classification of temporal signals in fixed-weights recurrent neural networks: an existence proof
     Категорія: math.OC, рік: 2007
     cosine: 0.8314

--- Топ-5 гібридний (RRF, k=60) ---
  1. Назва:     Optimization in Gradient Networks
     Категорія: cond-mat.stat-mech, рік: 2007
     RRF: 0.0308

  2. Назва:     On Punctured Pragmatic Space-Time Codes in Block Fading Channel
     Категорія: cs.IT, рік: 2007
     RRF: 0.0164

  3. Назва:     Multilayer Perceptron with Functional Inputs: an Inverse Regression Approach
     Категорія: math.ST, рік: 2007
     RRF: 0.0164

  4. Назва:     Trellis-Coded Quantization Based on Maximum-Hamming-Distance Binary Codes
     Категорія: cs.IT, рік: 2007
     RRF: 0.0161

  5. Назва:     The Netsukuku network topology
     Категорія: cs.NI, рік: 2007
     RRF: 0.0161


======================================================================
=== Запит (перефразування): "making computers understand human emotions from text" ===

--- Топ-5 BM25 ---
  1. Назва:     On the Development of Text Input Method - Lessons Learned
     Категорія: cs.CL, рік: 2007
     BM25: 21.8804

  2. Назва:     An Automated Evaluation Metric for Chinese Text Entry
     Категорія: cs.HC, рік: 2007
     BM25: 17.0865

  3. Назва:     Towards Understanding the Origin of Genetic Languages
     Категорія: q-bio.GN, рік: 2007
     BM25: 16.7227

  4. Назва:     Detecting anchoring in financial markets
     Категорія: q-fin.TR, рік: 2007
     BM25: 12.1845

  5. Назва:     Maximal C*-algebras of quotients and injective envelopes of C*-algebras
     Категорія: math.OA, рік: 2007
     BM25: 11.8844

--- Топ-5 векторний (Pinecone) ---
  1. Назва:     Opinion Dynamics and Sociophysics
     Категорія: physics.soc-ph, рік: 2007
     cosine: 0.8287

  2. Назва:     On the Development of Text Input Method - Lessons Learned
     Категорія: cs.CL, рік: 2007
     cosine: 0.8228

  3. Назва:     Extracting the hierarchical organization of complex systems
     Категорія: physics.soc-ph, рік: 2007
     cosine: 0.8092

  4. Назва:     Novelty and Collective Attention
     Категорія: cs.CY, рік: 2007
     cosine: 0.8028

  5. Назва:     Narratives within immersive technologies
     Категорія: cs.HC, рік: 2007
     cosine: 0.8021

--- Топ-5 гібридний (RRF, k=60) ---
  1. Назва:     On the Development of Text Input Method - Lessons Learned
     Категорія: cs.CL, рік: 2007
     RRF: 0.0325

  2. Назва:     Opinion Dynamics and Sociophysics
     Категорія: physics.soc-ph, рік: 2007
     RRF: 0.0164

  3. Назва:     An Automated Evaluation Metric for Chinese Text Entry
     Категорія: cs.HC, рік: 2007
     RRF: 0.0161

  4. Назва:     Towards Understanding the Origin of Genetic Languages
     Категорія: q-bio.GN, рік: 2007
     RRF: 0.0159

  5. Назва:     Extracting the hierarchical organization of complex systems
     Категорія: physics.soc-ph, рік: 2007
     RRF: 0.0159
```

### Порівняльна таблиця: три запити × три методи (перша позиція видачі)

| Запит | BM25 | Векторний | Гібридний (RRF) |
| ----- | ---- | --------- | --------------- |
| "BERT fine-tuning" (точний термін) | A New Measure of Fine Tuning (hep-ph) — точний збіг терміна «fine-tuning», але з фізики | Misere quotients for impartial games (math.CO) — промах, тематичного збігу немає | A New Measure of Fine Tuning — виграв лексичний збіг |
| "Yann LeCun convolutional networks" (ім'я автора) | On Punctured Pragmatic Space-Time Codes (cs.IT) — зачепився за «convolutional» у сенсі згорткових кодів | Multilayer Perceptron with Functional Inputs (math.ST) — тематично найближче до нейромереж | Optimization in Gradient Networks — документ з обох списків обійшов лідерів кожного |
| "making computers understand human emotions from text" (перефразування) | On the Development of Text Input Method (cs.CL) — збіг слів «text», «understanding» | Opinion Dynamics and Sociophysics (physics.soc-ph) — тематично про думки/настрої людей | On the Development of Text Input Method — підтверджений обома методами |

Важливий контекст для інтерпретації: у корпусі 2007 року немає ні BERT , ні статей LeCun серед перших 10 000 записів дампу, ні робіт по sentiment analysis.

### Який метод дав кращий результат і чому?

Залежить від типу запиту. Точний термін — BM25: «fine-tuning» знайдено дослівно, тоді як вектор на короткому запиті з невідомою абревіатурою BERT видав випадкові результати. Перефразування — векторний: Opinion Dynamics and Sociophysics тематично найближча до запиту про емоції, а BM25 механічно зібрав документи зі словами «text» і «understanding». Запит з ім'ям автора провалили обидва: імен немає ні в анотаціях (BM25 знайшов згорткові коди замість згорткових мереж), ні в ембеддингах. Загальне правило: точні терміни й абревіатури — BM25; описові запити природною мовою — вектор; пошук за автором чи роком — це задача фільтрів по метаданих, а не повнотекстового пошуку.

### Чи є документи в топ-5 гібридного пошуку, яких немає в топ-5 окремих методів, і чому?

Документів поза обома топ-5 немає — при малому перетині списків RRF просто перемішує лідерів обох методів. Але у запиті про LeCun видно головний ефект фьюжна: Optimization in Gradient Networks став №1 гібрида (RRF 0.0308 — подвійний внесок 1/64 + 1/66), хоча в BM25 він був лише четвертим, а у векторному топ-5 його немає взагалі (6–10 позиція). Документ, який обидва методи вважають помірно релевантним, обійшов одноосібних лідерів — збіг двох слабких сигналів надійніший за один сильний.

### Як зміна параметра k в RRF впливає на видачу (наприклад, k=60 vs k=1)?

k визначає, що важливіше — позиція в списку чи присутність в обох списках. При k=60 сусідні позиції майже рівноцінні (1/61 проти 1/62), тому подвійна присутність (~0.03) гарантовано б'є одинарне перше місце (~0.016) — так Gradient Networks і виграв. При k=1 навпаки: перше місце дає 0.5, і той самий документ (1/5 + 1/7 ≈ 0.34) лідера вже не обійшов би. Малий k — «чергування перших місць» методів, великий — «голосування консенсусом». Стандартне k=60 з оригінальної статті про RRF — емпіричний баланс.

## Частина 6 — Аналіз і висновки

### 1. Семантичний пошук vs BM25

У цій роботі кожен метод виграв на своєму типі запиту. BM25 виграв на «BERT fine-tuning»: він дослівно знайшов термін «fine-tuning» у заголовках (A New Measure of Fine Tuning, hep-ph), тоді як векторний пошук на короткому запиті з абревіатурою, якої немає в корпусі, повернув тематично випадкові документи зі скорами 0.85 — семантика запиту з двох токенів для моделі майже порожня. Векторний пошук виграв на перефразуванні «making computers understand human emotions from text»: він підняв Opinion Dynamics and Sociophysics і Novelty and Collective Attention — статті про моделювання людських думок і настроїв, з якими у запиту немає жодного спільного слова; BM25 тут зміг лише зібрати документи з буквальними «text» і «understanding» у будь-якому контексті. Загальне правило: BM25 — коли користувач знає точні слова (термін, абревіатура, назва методу, цитата); векторний пошук — коли користувач описує потребу своїми словами і лексика запиту не збігається з лексикою документів. У реальній системі це не «або-або»: гібрид із RRF дає стійкий результат на обох типах, що й показала частина 5.

### 2. Вплив розміру чанка

Занадто маленький чанк (10–15 слів) дає розмитий ембеддинг: у короткому фрагменті мало семантичного сигналу, і вектор виявляється «недалеко від усього одразу». Це видно в нашому прогоні 05: 12-слівний хвостовий чанк статті про пошук екзопланет став першим результатом на запит про нейромережі (0.7694), не маючи до нього жодного стосунку. Крім того, дрібні чанки роздувають індекс і розривають зв'язні думки: відповідь на запит виявляється розмазаною по кількох сусідніх чанках, і жоден із них окремо не набирає високого скору. Занадто великий чанк (500+ слів) має протилежну проблему: він перевищує ліміт входу моделі (512 токенів для SPECTER2 — усе зайве мовчки відкидається, тобто хвіст тексту взагалі не потрапляє у вектор), а до ліміту — змішує кілька тем в одному векторі, усереднюючи їх; специфічний запит по одній із тем отримує ослаблений скор. Універсального оптимуму немає — розмір залежить від гранулярності запитів (шукаємо факт чи документ цілком) і від структури текстів, але робочий орієнтир — чанк, що вміщує одну закінчену думку: для наших анотацій це 40–80 слів, для документації чи книжок — зазвичай 100–300 слів з невеликим перекриттям. Semantic-стратегія з прив'язкою до меж речень при цьому дає передбачуваніші чанки, ніж фіксоване вікно.

### 3. Невідповідна метрика

Для одиничних векторів (‖a‖ = ‖b‖ = 1) розкриємо квадрат евклідової відстані через скалярний добуток:

```text
‖a − b‖² = (a − b)·(a − b) = ‖a‖² − 2(a · b) + ‖b‖² = 1 − 2(a · b) + 1 = 2 − 2·cos(a, b)
```

Тобто L2 — монотонно спадна функція косинусної схожості: що більший cosine, то менша відстань, взаємно однозначно. Наслідок: індекс Pinecone з metric="euclidean" на нормалізованих векторах повертав би той самий порядок документів, що й cosine-індекс — ранжування не зламалося б узагалі. Числова перевірка з частини 3: перший результат мав cosine 0.8294 і L2 0.5842, і справді √(2 − 2·0.8294) = √0.3412 ≈ 0.584. Змінилися б лише самі скори та їхня інтерпретація: замість «більше = релевантніше» в діапазоні [-1, 1] — «менше = релевантніше» в діапазоні [0, 2], що довелося б враховувати всюди, де скор використовується напряму (пороги відсікання, нормування для фьюжна, відображення користувачу). Важливо, що ця еквівалентність тримається виключно на нормалізації: щойно у вектора з'являється довільна довжина, L2 починає реагувати на неї, і порядки розходяться.

### 4. Обмеження Pinecone Starter

У межах цієї роботи ліміти Starter не заважали, але до деяких із них залишилося зовсім небагато. Використано 3 serverless-індекси з 5 дозволених (arxiv-papers і два індекси чанків) — ще одна пара експериментів із chunking уперлася б у ліміт. Сховище безкоштовного тіру — 2 ГБ: наші 10 000 векторів по 768 float32 займають ~30 МБ плюс метадані, тобто запас є, але він тане швидко. Інші обмеження, які проявилися б у продакшні: один регіон (AWS us-east-1), обмеження на частоту запитів, відсутність бекапів і колективного доступу. З датасетом у 10 мільйонів статей картина інша: самі вектори — 10⁷ × 768 × 4 байти ≈ 30 ГБ, з метаданими й службовими структурами — помітно більше, це вже платний тір у будь-якому razі. Вирішувати задачу можна так: (1) стискати вектори — квантизація до int8 або product quantization зменшує обсяг у 4–30 разів із прийнятною втратою якості, або перейти на модель з меншою розмірністю; (2) шардувати корпус по namespace (за роком, категорією) і фільтрувати на рівні запиту, щоб не сканувати весь індекс; (3) заливати дані паралельними батчами через кілька воркерів — послідовний upsert 10 мільйонів векторів батчами по 200, як у нашому 03, зайняв би близько доби; (4) окремо порахувати економіку: на таких обсягах self-hosted Qdrant на власному сервері з 64 ГБ пам'яті може виявитися дешевшим за керований сервіс — це те саме порівняння з частини 1.2, тільки з іншою відповіддю, бо змінився масштаб. Генерація ембеддингів для 10 мільйонів текстів — окрема задача (на нашому темпі ~46 текстів/с це ~2.5 доби на одній машині), яка вимагає GPU-батчінгу.
