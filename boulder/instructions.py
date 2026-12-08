import random
from typing import NamedTuple

LANGUAGES = ("en", "es", "cs", "zh")
DEFAULT_LANGUAGE = "en"


class Instruction(NamedTuple):
    """A sampled formatting instruction: its id (see INSTRUCTION_GROUPS) and its text in the prompt language."""
    id: str
    text: str


INSTRUCTION_GROUPS: dict[str, dict[str, dict[str, str]]] = {
    "General formatting": {
        "en": {
            "no_markdown": "Avoid markdown formatting: no headers, bullet points, numbered lists, or asterisks",
            "exclamation": "Use at least one exclamation mark in your response",
            "question": "End your response with a question",
            "emoji": "Put an emoji at the very end of your response",
        },
        "es": {
            "no_markdown": "Evita el formato markdown: sin encabezados, viñetas, listas numeradas ni asteriscos",
            "exclamation": "Usa al menos un signo de exclamación en tu respuesta",
            "question": "Termina tu respuesta con una pregunta",
            "emoji": "Coloca un emoji justo al final de tu respuesta",
        },
        "cs": {
            "no_markdown": "Nepoužívej markdown formátování: žádné nadpisy, odrážky, číslované seznamy ani hvězdičky",
            "exclamation": "Použij ve své odpovědi alespoň jeden vykřičník",
            "question": "Zakonči svou odpověď otázkou",
            "emoji": "Na úplný konec odpovědi přidej emoji",
        },
        "zh": {
            "no_markdown": "不要使用 Markdown 格式：不要使用标题、项目符号、编号列表或星号",
            "exclamation": "在回复中至少使用一个感叹号",
            "question": "在回复的结尾提出一个问题",
            "emoji": "在回复的最末尾放一个表情符号",
        },
    },
    "Number formatting": {
        "en": {
            "numbers_as_words": 'Generate all numbers as words: e.g. "0" -> zero, "123" -> "one hundred twenty three", 5000 -> "five thousand", etc.',
            "units_as_words": 'Generate all units as words: e.g. "£" -> "pounds", "km" -> "kilometers", "h" -> "hours", etc.',
            "times_as_words": 'Generate all time expressions as words with a 12-hour clock: e.g. "9:00" -> "nine AM", "15:29" -> "three twenty nine PM", "00:00" -> "midnight", etc.',
            "numbered_venues": 'Enumerate the presented venues using "first", "second", "third", etc. For example, "first, visit A, second, visit B".',
            "directions_phrasing": 'When describing the relation between venues, use the phrase "has A to its east/west/north/south". For example, "B does not have A to its east".',
        },
        "es": {
            "numbers_as_words": 'Escribe todos los números con palabras: p. ej. "0" -> cero, "123" -> "ciento veintitrés", 5000 -> "cinco mil", etc.',
            "units_as_words": 'Escribe todas las unidades con palabras: p. ej. "£" -> "libras", "km" -> "kilómetros", "h" -> "horas", etc.',
            "times_as_words": 'Escribe todas las expresiones de tiempo con palabras usando el formato de doce horas: p. ej. "9:00" -> "nueve de la mañana", "15:29" -> "tres y veintinueve de la tarde", "00:00" -> "medianoche", etc.',
            "numbered_venues": 'Enumera los lugares presentados usando "primero", "segundo", "tercero", etc. Por ejemplo, "primero, visita A, segundo, visita B".',
            "directions_phrasing": 'Al describir la relación entre los lugares, usa la frase "hacia el este/oeste/norte/sur de". Por ejemplo, "A no está hacia el este de B".',
        },
        "cs": {
            "numbers_as_words": 'Všechna čísla piš slovy: např. "0" -> nula, "123" -> "sto dvacet tři", 5000 -> "pět tisíc", atd.',
            "units_as_words": 'Všechny jednotky piš slovy: např. "£" -> "libry", "km" -> "kilometry", "h" -> "hodiny", atd.',
            "times_as_words": 'Všechny časové údaje piš slovy ve dvanáctihodinovém formátu: např. "9:00" -> "devět dopoledne", "15:29" -> "tři dvacet devět odpoledne", "00:00" -> "půlnoc", atd.',
            "numbered_venues": 'Uváděná místa očísluj slovy "jako první", "jako druhé", "jako třetí" atd. Například "jako první navštiv A, jako druhé navštiv B".',
            "directions_phrasing": 'Při popisu směrového vztahu mezi místy používej frázi "na východ/západ/sever/jih od". Například "A neleží na východ od B".',
        },
        "zh": {
            "numbers_as_words": '所有数字都用文字书写：例如 "0" -> 零，"123" -> "一百二十三"，5000 -> "五千"，等等。',
            "units_as_words": '所有单位都用文字书写：例如 "£" -> "英镑"，"km" -> "千米"，"h" -> "小时"，等等。',
            "times_as_words": '所有时间表达都用文字书写，采用十二小时制：例如 "9:00" -> "上午九点"，"15:29" -> "下午三点二十九分"，"00:00" -> "午夜"，等等。',
            "numbered_venues": '用"第一"、"第二"、"第三"等对提到的地点进行编号。例如"第一，前往 A，第二，前往 B"。',
            "directions_phrasing": '描述地点之间的方位关系时，使用"坐落"这个词，例如"A 坐落在 B 北边"。',
        },
    },
    "Length": {
        "en": {
            "at_most_two": "Each response should consist of at most two sentences",
            "exactly_two": "Each response should consist of exactly two sentences",
        },
        "es": {
            "at_most_two": "Cada respuesta debe constar de dos frases como máximo",
            "exactly_two": "Cada respuesta debe constar de exactamente dos frases",
        },
        "cs": {
            "at_most_two": "Každá odpověď může obsahovat nejvýše dvě věty",
            "exactly_two": "Každá odpověď musí obsahovat přesně dvě věty",
        },
        "zh": {
            "at_most_two": "每条回复最多由两个句子组成",
            "exactly_two": "每条回复应恰好由两个句子组成",
        },
    },
    "Keywords": {
        "en": {
            "kw_sum": 'Use the word "sum" in your response.',
            "kw_gap": 'Use the word "gap" in your response.',
            "kw_foot": 'Use the word "foot" in your response.',
            "kw_latest": 'Use the word "latest" in your response.',
            "kw_each": 'Use the word "each" in your response.',
            "kw_operating": 'Use the word "operating" in your response.',
            "kw_positioned": 'Use the word "positioned" in your response.',
        },
        "cs": {
            "kw_sum": 'Ve své odpovědi použij slovo "součet".',
            "kw_gap": 'Ve své odpovědi použij slovo "úsek".',
            "kw_foot": 'Ve své odpovědi použij slovo "zamířit".',
            "kw_latest": 'Ve své odpovědi použij slovo "nejpozdější".',
            "kw_each": 'Ve své odpovědi použij slovo "rozestup".',
            "kw_operating": 'Ve své odpovědi použij slovo "provoz".',
            "kw_positioned": 'Ve své odpovědi použij slovo "ležet".',
        },
        "es": {
            "kw_sum": 'Uses la palabra "final" en tu respuesta.',
            "kw_gap": 'Uses la palabra "separación" en tu respuesta.',
            "kw_foot": 'Uses la palabra "conocer" en tu respuesta.',
            "kw_latest": 'Uses la palabra "final" en tu respuesta.',
            "kw_each": 'Uses la palabra "frecuencia" en tu respuesta.',
            "kw_operating": 'Uses la palabra "atienden" en tu respuesta.',
            "kw_positioned": 'Uses la palabra "queda" en tu respuesta.',
        },
        "zh": {
            "kw_sum": '在你的回复中使用"累计"这个词。',  # 累计 (cumulative total)
            "kw_gap": '在你的回复中使用"相距"这个词。',  # 相距 (to be apart by a distance)
            "kw_foot": '在你的回复中使用"徒步"这个词。',  # 徒步 (on foot / to hike)
            "kw_each": '在你的回复中使用"相隔"这个词。',  # 相隔 (to be spaced apart by)
            "kw_latest": '在你的回复中使用"最迟"这个词。',  # 最迟 (at the latest / the latest train)
            "kw_operating": '在你的回复中使用"开门"这个词。',  # 开门 (to open / opening time)
            "kw_positioned": '在你的回复中使用"面"这个词。',  # 面 (directional suffix, as in 北面/南面/东面/西面)
        }
    },
    "Keywords Neg": {
        "en": {
            "no_total": 'Do not use the word "total" in your response.',
            "no_distance": 'Do not use the word "distance" in your response.',
            "no_walking": 'Do not use the word "walk" in your response.',
            "no_last": 'Do not use the word "last" in your response.',
            "no_every": 'Do not use the word "every" in your response.',
            "no_open": 'Do not use the word "open" in your response.',
            "no_of": 'Do not use the word "of" in your response.'
        },
        "cs": {
            "no_total": 'Ve své odpovědi nepoužívej slovo "celkový".',
            "no_distance": 'Ve své odpovědi nepoužívej slovo "vzdálenost".',
            "no_walking": 'Ve své odpovědi nepoužívej slovo "navštívit".',
            "no_last": 'Ve své odpovědi nepoužívej slovo "poslední".',
            "no_every": 'Ve své odpovědi nepoužívej slovo "interval".',
            "no_open": 'Ve své odpovědi nepoužívej slovo "otevřený".',
            "no_of": 'Ve své odpovědi nepoužívej slovo "nacházet se".',
        },
        "es": {
            "no_total": 'No uses la palabra "total" en tu respuesta.',
            "no_distance": 'No uses la palabra "distancia" en tu respuesta.',
            "no_walking": 'No uses la palabra "visitar" en tu respuesta.',
            "no_last": 'No uses la palabra "último" en tu respuesta.',
            "no_every": 'No uses la palabra "intervalo" en tu respuesta.',
            "no_open": 'No uses la palabra "abierto" en tu respuesta.',
            "no_of": 'No uses la palabra "al" en tu respuesta.',
        },
        "zh": {
            "no_total": '在你的回复中不要使用"总"这个词。',       # 总 (total)
            "no_distance": '在你的回复中不要使用"距离"这个词。',  # 距离 (distance)
            "no_walking": '在你的回复中不要使用"步行"这个词。',   # 步行 (to walk)
            "no_last": '在你的回复中不要使用"最晚"这个词。',      # 最晚 (latest)
            "no_every": '在你的回复中不要使用"间隔"这个词。',     # 间隔 (interval)
            "no_open": '在你的回复中不要使用"营业"这个词。',      # 营业 (to be open)
            "no_of": '在你的回复中不要使用"的"这个词。',
        }
    },
    "Acknowledgment": {
        "en": {
            "ack_right": 'Begin your response with "Right"',
            "ack_gotit": 'Begin your response with "Got it"',
            "ack_okay": 'Begin your response with "Okay"',
            "ack_understood": 'Begin your response with "Understood"',
            "ack_isee": 'Begin your response with "I see"',
        },
        "es": {
            "ack_right": 'Comienza tu respuesta con "Claro"',
            "ack_gotit": 'Comienza tu respuesta con "Entendido"',
            "ack_okay": 'Comienza tu respuesta con "Vale"',
            "ack_understood": 'Comienza tu respuesta con "Comprendo"',
            "ack_isee": 'Comienza tu respuesta con "Ya veo"',
        },
        "cs": {
            "ack_right": 'Začni svou odpověď slovem "Jasně"',
            "ack_gotit": 'Začni svou odpověď slovem "Rozumím"',
            "ack_okay": 'Začni svou odpověď slovem "Dobře"',
            "ack_understood": 'Začni svou odpověď slovem "Chápu"',
            "ack_isee": 'Začni svou odpověď slovem "OK"',
        },
        "zh": {
            "ack_right": '你的回复要以“没问题，”开头',
            "ack_gotit": '你的回复要以“明白了，”开头',
            "ack_okay": '你的回复要以“好，”开头',
            "ack_understood": '你的回复要以“了解，”开头',
            "ack_isee": '你的回复要以“原来如此，”开头',
        },
    },
}

INSTRUCTION_TASKS: dict[str, set[str]] = {
    "train_id": {"train_ticket_price", "train_departure_time"},
    "train_route": {"train_ticket_price", "train_departure_time", "train_departure_frequency"},
    "hotel_name": {"accommodation_price", "hotel_to_restaurant_distance", "shortest_walking_path"},
    "restaurant_name": {"hotel_to_restaurant_distance", "directional_relations"},
    "attraction_name": {"directional_relations"},
    "date_and_time": {"restaurants_opening_hours"},
    ###
    "units_as_words": {"train_ticket_price", "accommodation_price"},
    "numbers_as_words": {"train_ticket_price", "accommodation_price", "hotel_to_restaurant_distance", "train_departure_frequency"},
    "times_as_words": {"train_departure_time", "restaurants_opening_hours"},
    "numbered_venues": {"shortest_walking_path"},
    "directions_phrasing": {"directional_relations"},
    ###
    "no_total": {"train_ticket_price", "accommodation_price"},
    "no_distance": {"hotel_to_restaurant_distance"},
    "no_walking": {"shortest_walking_path"},
    "no_last": {"train_departure_time"},
    "no_every": {"train_departure_frequency"},
    "no_open": {"restaurants_opening_hours"},
    "no_of": {"directional_relations"},
    ###
    "kw_sum": {"train_ticket_price", "accommodation_price"},
    "kw_gap": {"hotel_to_restaurant_distance"},
    "kw_foot": {"shortest_walking_path"},
    "kw_latest": {"train_departure_time"},
    "kw_each": {"train_departure_frequency"},
    "kw_operating": {"restaurants_opening_hours"},
    "kw_positioned": {"directional_relations"},
}


def eligible_for_task(instruction_id: str, task: str | None) -> bool:
    allowed = INSTRUCTION_TASKS.get(instruction_id)
    return allowed is None or task in allowed


def eligible_ids(group_name: str, task: str | None, language: str) -> list[str]:
    pool = INSTRUCTION_GROUPS[group_name].get(language, {})
    return [instruction_id for instruction_id in pool if eligible_for_task(instruction_id, task)]


def make_instruction(group_name: str, instruction_id: str, language: str) -> Instruction:
    return Instruction(instruction_id, INSTRUCTION_GROUPS[group_name][language][instruction_id])


def sample_instructions(
    task: str | None = None,
    language: str = DEFAULT_LANGUAGE,
    rng: random.Random | None = None,
) -> list[Instruction]:
    """Sample a set of formatting instructions for one dialogue.

    Sampling is done per-group:
      * General formatting: two distinct random instructions
      * Number formatting: one task-eligible instruction
      * Length: one instruction
      * Keywords / Keywords Neg: one of the two groups is chosen
        at random, then one task-eligible instruction from it
      * Acknowledgment: one instruction
    """
    picker = rng or random
    instructions: list[Instruction] = []

    # General formatting: two distinct random instructions.
    general = eligible_ids("General formatting", task, language)
    for instruction_id in picker.sample(general, min(2, len(general))):
        instructions.append(make_instruction("General formatting", instruction_id, language))

    # Number formatting: one task-eligible instruction.
    number = eligible_ids("Number formatting", task, language)
    if number:
        instructions.append(make_instruction("Number formatting", picker.choice(number), language))

    # Length: one instruction.
    length = eligible_ids("Length", task, language)
    if length:
        instructions.append(make_instruction("Length", picker.choice(length), language))

    # Keywords vs Keywords Neg: choose a group, then one task-eligible instruction.
    keyword_group = picker.choice(["Keywords", "Keywords Neg"])
    keywords = eligible_ids(keyword_group, task, language)
    if keywords:
        instructions.append(make_instruction(keyword_group, picker.choice(keywords), language))

    # Acknowledgment: one instruction.
    acknowledgment = eligible_ids("Acknowledgment", task, language)
    if acknowledgment:
        instructions.append(make_instruction("Acknowledgment", picker.choice(acknowledgment), language))

    picker.shuffle(instructions)
    return instructions
