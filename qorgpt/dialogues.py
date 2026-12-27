"""Small, deterministic Russian SFT exercises. Never used at inference."""
import random

# Each noun takes два, три, четыре. Keep the vocabulary concrete and unambiguous.
GROUPS = {
    "фрукта": "яблоко банан груша апельсин персик слива манго абрикос",
    "овоща": "морковь свёкла огурец лук капуста редис кабачок картофель",
    "цвета": "красный жёлтый зелёный синий белый чёрный фиолетовый серый",
    "дерева": "берёза сосна дуб ель клён липа осина ясень",
    "города": "Москва Казань Омск Самара Пермь Минск Рим Париж",
    "животных": "лиса волк медведь слон тигр заяц жираф кошка",
    "напитка": "чай кофе сок вода компот морс лимонад какао",
    "вида спорта": "хоккей теннис футбол баскетбол бокс плавание волейбол биатлон",
    "музыкальных инструмента": "скрипка гитара флейта барабан рояль арфа труба саксофон",
    "предмета мебели": "шкаф кресло стол стул диван кровать комод табурет",
    "месяца": "январь февраль март апрель май июнь июль август сентябрь октябрь ноябрь декабрь",
    "дня недели": "понедельник вторник среда четверг пятница суббота воскресенье",
    "языка программирования": "Python Java Kotlin Rust Go JavaScript Swift Ruby",
    "школьных предмета": "математика физика история география биология химия литература музыка",
    "цветка": "роза ромашка тюльпан лилия пион ирис астра гвоздика",
    "вида транспорта": "автобус поезд самолёт трамвай велосипед троллейбус автомобиль паром",
}
FORMATS = {"через запятую": ", ", "по одному в строке": "\n", "через пробел": " "}
SMALL_TALK = (
    ("Как ты?", "Всё хорошо, спасибо! А ты как?"),
    ("как у тебя дела", "Спасибо, всё хорошо! А у тебя?"),
    ("Как настроение?", "Отличное! Как у тебя?"),
    ("Привет!", "Привет! Чем могу помочь?"),
    ("спасибо", "Пожалуйста!"),
    ("Пока!", "До встречи!"),
)


def dialogue(*pairs):
    return {"messages": [{"role": role, "content": text} for pair in pairs
                         for role, text in zip(("user", "assistant"), pair)]}


def turn_examples(seed):
    """Same history, different next requests. Also vary what precedes a request."""
    rng = random.Random(seed)
    exercises = []
    for group, words in GROUPS.items():
        pool = words.split()
        rng.shuffle(pool)
        for n, number in enumerate(("два", "три", "четыре"), 2):
            for style, sep in FORMATS.items():
                for verb in ("Назови", "Напиши", "Укажи", "Перечисли"):
                    # Reserve the fruit instruction for evaluation, with or without punctuation.
                    if verb == "Перечисли" and group == "фрукта" and n == 3 and style == "через запятую":
                        continue
                    # Rotate through a group so adjacent items are consistently distinct.
                    start = rng.randrange(len(pool))
                    items = (pool + pool)[start:start + n]
                    count = str(n) if verb == "Укажи" else number
                    question = f"{verb} {count} {group} {style}."
                    exercises.append(((question, sep.join(items)), items, style))

    vocabulary = " ".join(GROUPS.values()).split()
    rng.shuffle(exercises)
    for i, (first, items, style) in enumerate(exercises):
        other = rng.choice([f for f in FORMATS if f != style])
        # Contrast two valid prior answers to the very same question. The
        # model must read the history instead of guessing from the category.
        task = rng.randrange(5)
        for ordered in (items, items[::-1]):
            follow = [
                ("Повтори только первое слово.", ordered[0]),
                ("Напиши только последнее слово.", ordered[-1]),
                ("Сколько здесь слов? Ответь цифрой.", str(len(ordered))),
                (f"Теперь те же слова {other}.", FORMATS[other].join(ordered)),
                ("В обратном порядке через запятую.", ", ".join(reversed(ordered))),
            ][task]
            yield dialogue((first[0], FORMATS[style].join(ordered)), follow)

        a, b = rng.randint(1, 25), rng.randint(1, 25)
        word = rng.choice("солнце радуга облако гора озеро звезда река ветер".split())
        switch = rng.choice([
            rng.choice(SMALL_TALK),
            (f"Сколько будет {a} + {b}? Только число.", str(a + b)),
            (f"Повтори без пояснений слово «{word}».", word),
            exercises[i - 1][0],
        ])
        yield dialogue(first, switch)
        yield dialogue(switch, first)

        # The same follow-up needs a different answer for each ordering.
        words = rng.sample(vocabulary, len(items))
        remember = ("Запомни эти слова: " + ", ".join(words) + ".", "Запомнила.")
        yield dialogue(remember, rng.choice([
            ("Какое слово было первым?", words[0]),
            ("Какое слово было последним?", words[-1]),
            ("Второе слово?", words[1]),
        ]))
