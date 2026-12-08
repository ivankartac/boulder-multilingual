import datetime
import json
import math
import uuid
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np
from astral import LocationInfo
from astral.sun import sun
from jinja2 import Template

from boulder.domains.db import AttractionDB, HotelDB, RestaurantDB, TrainDB


DB_DIR = Path(__file__).resolve().parent.parent / "data" / "db"

DB_CLASSES = {
    "train_db": TrainDB,
    "hotel_db": HotelDB,
    "restaurant_db": RestaurantDB,
    "attraction_db": AttractionDB,
}


def number_to_word(n: int, language: str = "en", gender: str = "m") -> str:
    if language == "en":
        words = {
            0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
            6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
            11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen",
            16: "sixteen", 17: "seventeen", 18: "eighteen", 19: "nineteen", 20: "twenty"
        }
    elif language == "cs":
        words = {
            0: "nula", 1: {"m": "jeden", "f": "jednu"}, 2: {"m": "dva", "f": "dvě"}, 3: "tři", 4: "čtyři", 5: "pět",
            6: "šest", 7: "sedm", 8: "osm", 9: "devět", 10: "deset",
            11: "jedenáct", 12: "dvanáct", 13: "třináct", 14: "čtrnáct", 15: "patnáct",
            16: "šestnáct", 17: "sedmnáct", 18: "osmnáct", 19: "devatenáct", 20: "dvacet"
        }
    elif language == "es":
        words = {
            0: "cero", 1: {"m": "uno", "f": "una"}, 2: "dos", 3: "tres", 4: "cuatro", 5: "cinco",
            6: "seis", 7: "siete", 8: "ocho", 9: "nueve", 10: "diez",
            11: "once", 12: "doce", 13: "trece", 14: "catorce", 15: "quince",
            16: "dieciséis", 17: "diecisiete", 18: "dieciocho", 19: "diecinueve", 20: "veinte"
        }
    elif language == "zh":
        words = {
            0: "零", 1: "一", 2: "两", 3: "三", 4: "四", 5: "五",
            6: "六", 7: "七", 8: "八", 9: "九", 10: "十",
            11: "十一", 12: "十二", 13: "十三", 14: "十四", 15: "十五",
            16: "十六", 17: "十七", 18: "十八", 19: "十九", 20: "二十"
        }
    else:
        raise NotImplementedError(f"Language {language} is not supported.")
    if n in words:
        if isinstance(words[n], dict):
            return words[n][gender]
        return words[n]
    if language == "en" and 21 <= n <= 99:
        tens_words = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty",
                      6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}
        tens, unit = divmod(n, 10)
        return tens_words[tens] + (f"-{words[unit]}" if unit else "")
    if language == "zh" and 21 <= n <= 99:
        tens, unit = divmod(n, 10)
        return "二三四五六七八九"[tens - 2] + "十" + ("一二三四五六七八九"[unit - 1] if unit else "")
    if language == "es" and 21 <= n <= 99:
        veintis = {21: "veintiún" if gender == "m" else "veintiuna", 22: "veintidós",
                   23: "veintitrés", 24: "veinticuatro", 25: "veinticinco",
                   26: "veintiséis", 27: "veintisiete", 28: "veintiocho", 29: "veintinueve"}
        if n in veintis:
            return veintis[n]
        tens_words = {3: "treinta", 4: "cuarenta", 5: "cincuenta", 6: "sesenta",
                      7: "setenta", 8: "ochenta", 9: "noventa"}
        tens, unit = divmod(n, 10)
        if unit == 0:
            return tens_words[tens]
        unit_word = ("un" if gender == "m" else "una") if unit == 1 else words[unit]
        return f"{tens_words[tens]} y {unit_word}"
    if language == "cs" and 21 <= n <= 99:
        tens_words = {2: "dvacet", 3: "třicet", 4: "čtyřicet", 5: "padesát",
                      6: "šedesát", 7: "sedmdesát", 8: "osmdesát", 9: "devadesát"}
        tens, unit = divmod(n, 10)
        if unit == 0:
            return tens_words[tens]
        if unit == 1:
            unit_word = "jedna"
        elif isinstance(words[unit], dict):
            unit_word = words[unit][gender]
        else:
            unit_word = words[unit]
        return f"{tens_words[tens]} {unit_word}"
    return str(n)


def people_count_phrase(n: int, language: str = "en") -> str:
    """How the train-price task states the number of travellers: the number word
    ("four"), which the prompts embed in a sentence, except in Czech, where it is
    the whole sentence ("Bylo by to pro čtyři lidi")."""
    if language in ("en", "es", "zh"):
        return number_to_word(n, language)
    elif language == "cs":
        return f"Bylo by to pro {number_to_word(n, 'cs')} {cs_plural(n, 'člověka', 'lidi', 'lidí')}"
    else:
        raise NotImplementedError(f"Language {language} is not supported.")


# Weekday -> localized form (English capitalizes the key instead).
WEEKDAYS = {
    "cs": {
        "monday": "v pondělí",
        "tuesday": "v úterý",
        "wednesday": "ve středu",
        "thursday": "ve čtvrtek",
        "friday": "v pátek",
        "saturday": "v sobotu",
        "sunday": "v neděli",
    },
    "es": {
        "monday": "lunes",
        "tuesday": "martes",
        "wednesday": "miércoles",
        "thursday": "jueves",
        "friday": "viernes",
        "saturday": "sábado",
        "sunday": "domingo",
    },
    "zh": {
        "monday": "周一",
        "tuesday": "周二",
        "wednesday": "周三",
        "thursday": "周四",
        "friday": "周五",
        "saturday": "周六",
        "sunday": "周日",
    },
}


def localize_weekday(weekday: str, language: str = "en") -> str:
    if language == "en":
        return weekday.capitalize()
    return WEEKDAYS[language][weekday.lower()]


def localize_departure(station: str, language: str = "en") -> str:
    name = capitalize_name(station)
    if language != "cs":
        return name
    head = station.strip().lower()
    if len(head) >= 2 and head[0] in "szšž" and head[1] not in "aeiouyáéíóúůý":
        return f"ze {name}"
    return f"z {name}"


# Czech feminine-adjective stems for each food type in the restaurant DB
CS_FOOD_STEMS = {
    "african": "africk",
    "asian oriental": "asijsk",
    "british": "britsk",
    "chinese": "čínsk",
    "european": "evropsk",
    "french": "francouzsk",
    "indian": "indick",
    "international": "mezinárodn",
    "italian": "italsk",
    "japanese": "japonsk",
    "korean": "korejsk",
    "lebanese": "libanonsk",
    "mediterranean": "středomořsk",
    "mexican": "mexick",
    "modern european": "moderní evropsk",
    "north american": "severoamerick",
    "portuguese": "portugalsk",
    "seafood": "ryb",
    "spanish": "španělsk",
    "thai": "thajsk",
    "turkish": "tureck",
    "vietnamese": "vietnamsk",
}

# Foods whose Czech adjective is a soft adjective (takes í/ích instead of é/ých).
CS_FOOD_SOFT = {"international", "seafood"}

# City area -> adjective describing it
AREA_ADJECTIVES = {
    "en": {
        "centre": "central",
    },
    "cs": {
        "centre": "v centrální",
        "east": "ve východní",
        "west": "v západní",
        "south": "v jižní",
        "north": "v severní",
    },
    "es": {
        "centre": "central",
        "east": "este",
        "west": "oeste",
        "south": "sur",
        "north": "norte",
    },
    "zh": {
        "centre": "中心",
        "east": "东部",
        "west": "西部",
        "south": "南部",
        "north": "北部",
    },
}

# Food category -> display form
FOOD_TYPES = {
    "en": {
        "african": "African",
        "asian oriental": "Asian Oriental",
        "british": "British",
        "chinese": "Chinese",
        "european": "European",
        "french": "French",
        "gastropub": "gastropub",
        "indian": "Indian",
        "international": "international",
        "italian": "Italian",
        "japanese": "Japanese",
        "korean": "Korean",
        "lebanese": "Lebanese",
        "mediterranean": "Mediterranean",
        "mexican": "Mexican",
        "modern european": "modern European",
        "north american": "North American",
        "portuguese": "Portuguese",
        "seafood": "seafood",
        "spanish": "Spanish",
        "thai": "Thai",
        "turkish": "Turkish",
        "vietnamese": "Vietnamese",
    },
    "es": {
        "african": "comida africana",
        "asian oriental": "comida asiática",
        "british": "comida británica",
        "chinese": "comida china",
        "european": "comida europea",
        "french": "comida francesa",
        "gastropub": "tipo gastropub",
        "indian": "comida india",
        "international": "comida internacional",
        "italian": "comida italiana",
        "japanese": "comida japonesa",
        "korean": "comida coreana",
        "lebanese": "comida libanesa",
        "mediterranean": "comida mediterránea",
        "mexican": "comida mexicana",
        "modern european": "comida europea moderna",
        "north american": "comida norteamericana",
        "portuguese": "comida portuguesa",
        "seafood": "marisco",
        "spanish": "comida española",
        "thai": "comida tailandesa",
        "turkish": "comida turca",
        "vietnamese": "comida vietnamita",
    },
    "zh": {
        "african": "非洲",
        "asian oriental": "亚洲",
        "british": "英国",
        "chinese": "中式",
        "european": "欧洲",
        "french": "法国",
        "gastropub": "酒馆式",
        "indian": "印度",
        "international": "国际",
        "italian": "意大利",
        "japanese": "日本",
        "korean": "韩国",
        "lebanese": "黎巴嫩",
        "mediterranean": "地中海",
        "mexican": "墨西哥",
        "modern european": "现代欧洲",
        "north american": "北美",
        "portuguese": "葡萄牙",
        "seafood": "海鲜",
        "spanish": "西班牙",
        "thai": "泰国",
        "turkish": "土耳其",
        "vietnamese": "越南",
    },
}

# Foods whose adjective can't be formed from a single stem
CS_FOOD_OVERRIDES = {
    "modern european": {
        "nom_sg": "moderní evropská",
        "acc_sg": "moderní evropskou",
        "masc_sg": "moderní evropský",
        "pl": "moderní evropské",
        "gen_pl": "moderních evropských",
    },
    "gastropub": {
        "nom_sg": "gastropub",
        "acc_sg": "gastropub",
        "masc_sg": "gastropub",
        "pl": "gastropub",
        "gen_pl": "gastropub",
    },
}


def localize_food_type(food_type: str, language: str = "en", count: int = 2,
                       nominative_singular: bool = False,
                       masculine_singular: bool = False) -> str:
    if language != "cs":
        return FOOD_TYPES[language].get(food_type, food_type)
    override = CS_FOOD_OVERRIDES.get(food_type)
    if override is not None:
        if masculine_singular:
            return override["masc_sg"]
        if nominative_singular:
            return override["nom_sg"]
        if count == 1:
            return override["acc_sg"]
        elif count in [2, 3, 4]:
            return override["pl"]
        else:
            return override["gen_pl"]
    stem = CS_FOOD_STEMS.get(food_type)
    if stem is None:
        return food_type
    soft = food_type in CS_FOOD_SOFT
    if masculine_singular:
        suffix = "í" if soft else "ý"
    elif nominative_singular:
        suffix = "í" if soft else "á"
    elif count == 1:
        suffix = "í" if soft else "ou"
    elif count in [2, 3, 4]:
        suffix = "í" if soft else "é"
    else:
        suffix = "ích" if soft else "ých"
    return stem + suffix


# Compass direction -> localized form ("north of").
DIRECTIONS = {
    "en": {},
    "cs": {
        "north": "severně",
        "south": "jižně",
        "east": "východně",
        "west": "západně",
    },
    "es": {
        "north": "norte",
        "south": "sur",
        "east": "este",
        "west": "oeste",
    },
    "zh": {
        "north": "北边",
        "south": "南边",
        "east": "东边",
        "west": "西边",
    },
}


def localize_direction(direction: str, language: str = "en") -> str:
    return DIRECTIONS[language].get(direction, direction)


# Attraction type -> localized noun
ATTRACTION_TYPES = {
    "en": {
        "architecture": "historic building",
        "boat": "boat tour",
        "concerthall": "concert hall",
        "entertainment": "entertainment venue",
        "mutliple sports": "sports complex",
        "swimmingpool": "swimming pool",
    },
    "cs": {
        "architecture": "architektonická památka",
        "boat": "vyhlídková loď",
        "cinema": "kino",
        "college": "kolej",
        "concerthall": "koncertní síň",
        "entertainment": "zábavní podnik",
        "museum": "muzeum",
        "mutliple sports": "sportovní centrum",
        "nightclub": "noční klub",
        "park": "park",
        "swimmingpool": "plavecký bazén",
        "theatre": "divadlo",
    },
    "es": {
        "architecture": "edificio histórico",
        "boat": "barco turístico",
        "cinema": "cine",
        "college": "colegio universitario",
        "concerthall": "auditorio",
        "entertainment": "lugar de entretenimiento",
        "museum": "museo",
        "mutliple sports": "complejo deportivo",
        "nightclub": "club nocturno",
        "park": "parque",
        "swimmingpool": "centro acuático",
        "theatre": "teatro",
    },
    "zh": {
        "architecture": "历史建筑",
        "boat": "游船",
        "cinema": "电影院",
        "college": "学院",
        "concerthall": "音乐厅",
        "entertainment": "娱乐场所",
        "museum": "博物馆",
        "mutliple sports": "综合运动中心",
        "nightclub": "夜店",
        "park": "公园",
        "swimmingpool": "游泳馆",
        "theatre": "剧院",
    },
}


def localize_attraction_type(attraction_type: str, language: str = "en") -> str:
    return ATTRACTION_TYPES[language].get(attraction_type, attraction_type)


# Price range -> Czech adjective
CS_PRICERANGE = {
    "cheap": {"m": "levný", "f": "levná", "n": "levné"},
    "moderate": {"m": "cenově dostupný", "f": "cenově dostupná", "n": "cenově dostupné"},
    "expensive": {"m": "dražší", "f": "dražší", "n": "dražší"},
}

# Accusative feminine, for templates that put the price range in an object slot
CS_PRICERANGE_ACC_F = {
    "cheap": "levnou",
    "moderate": "cenově dostupnou",
    "expensive": "dražší",
}

# Price range -> localized word
PRICERANGES = {
    "es": {
        "cheap": "económico",
        "moderate": "medio",
        "expensive": "alto",
    },
    "zh": {
        "cheap": "平价",
        "moderate": "中档",
        "expensive": "高档",
    },
}


def localize_pricerange(pricerange: str, language: str = "en", gender: str = "f",
                        case: str = "nom") -> str:
    if language == "en":
        return "moderately priced" if pricerange == "moderate" else pricerange
    elif language == "cs":
        if case == "acc" and gender == "f":
            return CS_PRICERANGE_ACC_F.get(pricerange, pricerange)
        forms = CS_PRICERANGE.get(pricerange)
        return forms[gender] if forms else pricerange
    return PRICERANGES[language].get(pricerange, pricerange)


# Hotel type -> localized noun
HOTEL_TYPES = {
    "en": {},
    "cs": {
        "hotel": "hotel",
        "guesthouse": "penzion",
    },
    "es": {
        "hotel": "hotel",
        "guesthouse": "alojamiento tipo pensión",
    },
    "zh": {
        "hotel": "酒店",
        "guesthouse": "旅馆",
    },
}

# Star rating -> Czech adjective
CS_STARS = {
    "1": "jednohvězdičkový",
    "2": "dvouhvězdičkový",
    "3": "tříhvězdičkový",
    "4": "čtyřhvězdičkový",
    "5": "pětihvězdičkový",
}


def localize_hotel_type(hotel_type: str, language: str = "en") -> str:
    return HOTEL_TYPES[language].get(hotel_type, hotel_type)


def format_price(price: str, language: str = "en") -> str:
    if language == "en" or not isinstance(price, str):
        return price
    low = price.lower()
    if "pound" not in low:
        return price
    amount = price[:low.index("pound")].strip()
    try:
        value = float(amount.replace(",", "."))
    except ValueError:
        return price

    if language == "zh":
        return f"{amount}英镑"

    amount_loc = amount.replace(".", ",")
    is_decimal = "." in amount or "," in amount
    if language == "es":
        unit = "libra" if value == 1 else "libras"
        return f"{amount_loc} {unit}"
    if language == "cs":
        unit = "libry" if is_decimal else cs_plural(value, "libra", "libry", "liber")
        return f"{amount_loc} {unit}"
    raise NotImplementedError(f"Language {language} is not supported.")


def cs_plural(n: float, one: str, few: str, many: str) -> str:
    """The Czech form for count `n`: `one` for 1, `few` for 2-4, `many` otherwise
    (e.g. vlak / vlaky / vlaků)."""
    if n == 1:
        return one
    return few if n in (2, 3, 4) else many


def join_list(items: list[str], language: str) -> str:
    """'A', 'A and B', 'A, B and C' in the given language (English uses the
    serial comma, 'A, B, and C'; Chinese joins with '、')."""
    if language == "zh":
        return "、".join(items)
    if len(items) == 1:
        return items[0]
    conjunction = {"en": "and", "cs": "a", "es": "y"}[language]
    serial_comma = "," if language == "en" and len(items) > 2 else ""
    return f"{', '.join(items[:-1])}{serial_comma} {conjunction} {items[-1]}"


# Appended to the baseline prompts of the tasks with map coordinates
UNITS_INFO = {
    "en": " Spatial coordinates are given in meters from the origin, a (0, 0) point in the southwest corner of the map.",
    "cs": " Prostorové souřadnice jsou uvedeny v metrech od počátku, bodu (0, 0) v jihozápadním rohu mapy.",
    "es": " Las coordenadas espaciales se dan en metros desde el origen, un punto (0, 0) en la esquina suroeste del mapa.",
    "zh": "空间坐标以米为单位，从原点（地图西南角的 (0, 0) 点）开始计算。",
}


def found_trains_phrase(num_trains: int, language: str) -> str:
    """The assistant's "I found N trains" after a train search."""
    word = number_to_word(num_trains, language)
    if language == "zh":
        return f"我为您找到了{word}班火车"
    if num_trains == 1:
        return {"en": "I found one train", "cs": "Našel jsem jeden vlak", "es": "He encontrado un tren"}[language]
    if language == "cs":
        return f"Našel jsem {word} {cs_plural(num_trains, 'vlak', 'vlaky', 'vlaků')}"
    if language == "es":
        return f"He encontrado {word} trenes"
    return f"I found {word} trains"


SUPPORTED_LANGUAGES = ("en", "cs", "es", "zh")


class BenchmarkGenerator(ABC):
    def __init__(self, rng: np.random.Generator, language: str = "en") -> None:
        if language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported language {language!r}; supported: {SUPPORTED_LANGUAGES}")
        self.rng = rng
        self.language = language

    def _load_db(self, table: str):
        base = table.split("-")[0]
        cls = DB_CLASSES[base]
        return cls.from_json(str(DB_DIR / f"{table}.json"), language=self.language)

    @abstractmethod
    def generate(self, dialogue_template: list[dict] | None = None) -> dict | None:
        pass

    def _random_date(self) -> datetime.date:
        return datetime.date(2025, 1, 1) + datetime.timedelta(
            days=int(self.rng.integers(0, 365))
        )

    def _random_time(self) -> datetime.time:
        return datetime.time(
            self.rng.integers(0, 24),
            self.rng.integers(0, 60),
            0,
        )

    def _rand_quarter(self) -> int:
        """A random minute on the quarter hour (0, 15, 30 or 45)."""
        return self.rng.choice([0, 15, 30, 45])

    def _tool_exchange(self, function_name: str, arguments: dict, response: str) -> tuple[dict, dict]:
        """An assistant message calling `function_name`, and the tool's `response` to it."""
        call_id = str(uuid.uuid4())
        call = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": function_name,
                        "arguments": arguments,
                    },
                }
            ],
        }
        return call, {"role": "tool", "id": call_id, "content": response}

    def _render_dialogue(self, dialogue_template: list[dict], placeholders: dict[str, dict], template_vars: dict) -> list[dict]:
        rendered_messages = []
        for message in dialogue_template:
            if message["role"] == "placeholder":
                placeholder_name = message["content"]
                if placeholder_name in placeholders:
                    message_rendered = placeholders[placeholder_name]
                else:
                    raise ValueError(f"Unknown placeholder: {placeholder_name}")
            else:
                content = Template(message["content"]).render(**template_vars)
                message_rendered = {"role": message["role"], "content": content}
            rendered_messages.append(message_rendered)
        return rendered_messages

    def _weighted_regional_sample(self, items_with_distances: list[tuple], n: int = 1, num_regions: int = 5):
        """
        Sample items using weighted regional sampling based on distance.

        Sorts items by distance, divides into regions with exponential decay
        probability (closer = more likely), and samples from selected regions.

        Args:
            items_with_distances: list of (item, distance) tuples
            n: number of items to sample
            num_regions: number of distance-based regions

        Returns:
            If n=1: (item, distance, region_idx)
            If n>1: (items_list, distances_list)
        """
        sorted_items = sorted(items_with_distances, key=lambda x: x[1])

        total_items = len(sorted_items)
        items_per_region = total_items // num_regions
        remainder = total_items % num_regions

        regions = [[] for _ in range(num_regions)]
        idx = 0
        for region_idx in range(num_regions):
            region_size = items_per_region + (1 if region_idx < remainder else 0)
            regions[region_idx] = sorted_items[idx:idx + region_size]
            idx += region_size

        region_probs = np.array([np.exp(-i) for i in range(num_regions)])
        region_probs = region_probs / region_probs.sum()

        def pick_region() -> int:
            """A region drawn by `region_probs`. If it is empty, the nearest
            non-empty one (farther first on ties)."""
            region_idx = self.rng.choice(num_regions, size=1, p=region_probs)[0]
            if regions[region_idx]:
                return region_idx
            for offset in range(1, num_regions):
                for candidate in (region_idx + offset, region_idx - offset):
                    if 0 <= candidate < num_regions and regions[candidate]:
                        return candidate
            return region_idx

        if n == 1:
            selected_region_idx = pick_region()
            chosen_item, chosen_distance = self.rng.choice(
                regions[selected_region_idx], size=1, replace=False
            )[0]
            return chosen_item, chosen_distance, selected_region_idx
        else:
            selected_items = []
            selected_distances = []

            for _ in range(n):
                selected_region_idx = pick_region()
                available_in_region = [
                    (item, dist)
                    for (item, dist) in regions[selected_region_idx]
                    if item not in selected_items
                ]

                if not available_in_region:
                    available_all = [
                        (item, dist)
                        for (item, dist) in sorted_items
                        if item not in selected_items
                    ]
                    if not available_all:
                        raise ValueError("Could not find enough unique items")
                    chosen_item, chosen_distance = self.rng.choice(
                        available_all, size=1, replace=False
                    )[0]
                else:
                    chosen_item, chosen_distance = self.rng.choice(
                        available_in_region, size=1, replace=False
                    )[0]

                selected_items.append(chosen_item)
                selected_distances.append(chosen_distance)

            return selected_items, selected_distances

    def _area_adj(self, area_value: str) -> str:
        return AREA_ADJECTIVES[self.language].get(area_value, area_value)

    @staticmethod
    def _format_pricerange(pricerange: str) -> str:
        if pricerange == "moderate":
            return "a moderately priced"
        article = "an" if pricerange == "expensive" else "a"
        return f"{article} {pricerange}"

    def _stars_phrase(self, stars: str) -> str:
        if stars in ["0", "?"]:
            return ""
        if self.language == "cs":
            return f"{CS_STARS.get(stars, stars + 'hvězdičkový')} "
        if self.language == "es":
            return f" de {stars} {'estrella' if stars == '1' else 'estrellas'}"
        if self.language == "zh":
            return f"{stars}星级"
        return f"{stars}-star "

    def _random_end_time(self, start_hour: int, start_minute: int, end_hour: int) -> datetime.time:
        if start_hour == end_hour:
            minute_choices = [x for x in [0, 15, 30, 45, 60] if x > start_minute]
        elif end_hour == start_hour + 1:
            minute_choices = [x for x in [0, 15, 30, 45, 60] if x >= start_minute]
        else:
            minute_choices = [0, 15, 30, 45]

        end_minute = self.rng.choice(minute_choices)
        if end_minute == 60:
            end_minute = 0
            end_hour = (end_hour + 1) % 24
        return datetime.time(end_hour, end_minute)


class TrainPriceGenerator(BenchmarkGenerator):
    BASELINE_PROMPTS = {
        "en": "Given the trains in JSON format below, calculate the total price. It would be for {people} people.{person_string} How much would it cost?\nA return ticket costs exactly twice the price of a single ticket.\n\nTrains:\n{train_json}",
        "cs": "Na základě níže uvedených vlaků ve formátu JSON spočítej celkovou cenu. {people}.{person_string} Kolik by to stálo?\nZpáteční jízdenka stojí přesně dvojnásobek ceny jednosměrné jízdenky.\n\nVlaky:\n{train_json}",
        "es": "Dados los trenes en formato JSON a continuación, calcula el precio total. Sería para {people} personas.{person_string} ¿Cuánto costaría?\nUn billete de ida y vuelta cuesta exactamente el doble que un billete de ida.\n\nTrenes:\n{train_json}",
        "zh": "根据以下 JSON 格式的火车信息，计算总价。一共是{people}人。{person_string}需要多少钱？\n往返票的价格正好是单程票的两倍。\n\n火车：\n{train_json}",
    }

    def generate(self, dialogue_template: list[dict] | None = None) -> dict:
        train_db = self._load_db("train_db")

        current_date = self._random_date()
        current_time = self._random_time()

        num_people = int(self.rng.integers(2, 7))

        people = []
        for _ in range(num_people):
            ticket_type_value = str(self.rng.choice(["return", "one-way"]))

            if self.rng.random() < 0.5:
                discount = float(self.rng.choice([0.20, 0.33, 0.50, 0.60]))
            else:
                discount = 0.0

            first_class = self.rng.random() < 0.25

            person = {
                "ticket_type": ticket_type_value,
                "discount": discount,
                "first_class": first_class,
            }
            people.append(person)

        train_schema = train_db.get_schema()

        departure = str(self.rng.choice(train_schema["departure"]["enum"], size=1, replace=False)[0])
        destinations = set(train.destination for train in train_db.query(departure=departure))
        destination = str(self.rng.choice(sorted(destinations), size=1, replace=False)[0])
        weekdays = set(train.day.value for train in train_db.query(departure=departure, destination=destination))
        weekday = str(self.rng.choice(sorted(weekdays), size=1, replace=False)[0])
        leave_ats = set(train.leave_at for train in train_db.query(departure=departure, destination=destination, weekday=weekday))
        leave_at = str(self.rng.choice(sorted(leave_ats), size=1, replace=False)[0])

        leave_at_time = datetime.datetime.strptime(leave_at, "%H:%M:%S").time()
        total_minutes = leave_at_time.hour * 60 + leave_at_time.minute
        rounded_minutes = round(total_minutes / 5) * 5
        if total_minutes >= rounded_minutes:
            start_minutes = rounded_minutes
            end_minutes = rounded_minutes + 10
        else:
            start_minutes = rounded_minutes - 10
            end_minutes = rounded_minutes

        start_time = f"{start_minutes // 60:02d}:{start_minutes % 60:02d}"
        end_time = f"{end_minutes // 60:02d}:{end_minutes % 60:02d}"

        train_parameters = {
            "departure": departure,
            "destination": destination,
            "weekday": weekday,
            "leave_before": leave_at[:-3],
            "leave_after": leave_at[:-3],
        }
        train = train_db.query(**train_parameters)[0]
        train_json = json.dumps(train.to_dict())

        person_string = ("" if self.language == "zh" else " ") + self._generate_person_descriptions(people)

        total_price = 0
        for person in people:
            unit_price = train.get_price_as_float(is_first_class=person["first_class"])
            if person["ticket_type"] == "return":
                total_price += unit_price * 2 * (1 - person["discount"])
            else:
                total_price += unit_price * (1 - person["discount"])

        num_people_phrase = people_count_phrase(num_people, self.language)
        prompt = self.BASELINE_PROMPTS[self.language].format(
            person_string=person_string,
            train_json=train_json,
            people=num_people_phrase,
        )

        tool_call_trains, tool_response_trains = self._tool_exchange("find_train", train_parameters, train_json)

        departure_capitalized = localize_departure(departure, self.language)
        destination_capitalized = capitalize_name(destination)
        weekday_localized = localize_weekday(weekday, self.language)

        placeholders = {
            "tool_call_trains": tool_call_trains,
            "tool_response_trains": tool_response_trains,
        }
        template_vars = {
            "departure": departure_capitalized,
            "destination": destination_capitalized,
            "weekday": weekday_localized,
            "start_time": start_time,
            "end_time": end_time,
            "leave_at": leave_at[:-3],
            "num_people": num_people_phrase,
            "person_string": person_string,
        }
        rendered_messages = self._render_dialogue(dialogue_template, placeholders, template_vars)

        return {
            "prompt_baseline": prompt,
            "messages_dialogue": rendered_messages,
            "target": total_price,
            "parameters": {
                "current_date": current_date.isoformat(),
                "current_time": current_time.isoformat("minutes"),
                "trains_params": train_parameters,
                "people": people,
                "selected_train": train.to_dict(),
            },
        }

    def _discount_phrase(self, discount: float, plural: bool = False) -> str:
        pct = int(discount * 100)
        if discount > 0:
            english = f"with {pct}% discounts" if plural else f"with a {pct}% discount"
            return {"en": english, "cs": f"se slevou {pct}%", "es": f"con un descuento del {pct}%"}[self.language]
        english = "without discounts" if plural else "without discount"
        return {"en": english, "cs": "bez slevy", "es": "sin descuento"}[self.language]

    def _add_discount_if_any(self, discount: float) -> str:
        if discount <= 0:
            return ""
        if self.language == "zh":
            return f"（{int(discount * 100)}%折扣）"
        return " " + self._discount_phrase(discount)

    def _ticket_description(self, person: dict) -> str:
        if self.language == "en":
            parts = ["a"]
            if person["first_class"]:
                parts.append("first class")
            parts += [person["ticket_type"], "ticket"]
        elif self.language == "cs":
            parts = ["první třídy"] if person["first_class"] else []
            ticket_type = "zpáteční" if person["ticket_type"] == "return" else "jednosměrnou"
            parts = [ticket_type, "jízdenku"] + parts
        elif self.language == "es":
            ticket_type = "de ida y vuelta" if person["ticket_type"] == "return" else "de ida"
            parts = ["un billete", ticket_type]
            if person["first_class"]:
                parts += ["de primera clase"]
        elif self.language == "zh":
            ticket_type = "往返" if person["ticket_type"] == "return" else "单程"
            seat = "一等座" if person["first_class"] else ""
            return f"一张{seat}{ticket_type}票" + self._add_discount_if_any(person["discount"])
        return f"{' '.join(parts)}" + self._add_discount_if_any(person["discount"])

    def _describe_person_simple(self, person: dict) -> str:
        if self.language == "en":
            verbs = ["am buying", "need", "would like"]
            pronoun = "I"
        elif self.language == "cs":
            verbs = ["potřebuju", "bych chtěl"]
            pronoun = "Já"
        elif self.language == "es":
            verbs = ["voy a comprar", "necesito", "quiero"]
            pronoun = "Yo"
        elif self.language == "zh":
            verb = self.rng.choice(["要买", "需要", "想要"])
            return f"我{verb}{self._ticket_description(person)}"
        verb = self.rng.choice(verbs)
        return f"{pronoun} {verb} {self._ticket_description(person)}"

    def _describe_single_person(self, person: dict) -> str:
        if self.language == "en":
            subjects = ["another person", "one more person"]
            verbs = ["is buying", "needs", "wants"]
        elif self.language == "cs":
            subjects = ["další osoba", "další cestující"]
            verbs = ["potřebuje", "bude chtít"]
        elif self.language == "es":
            subjects = ["otra persona", "una persona más"]
            verbs = ["va a comprar", "necesita", "quiere"]
        elif self.language == "zh":
            subject = self.rng.choice(["另一位", "还有一位"])
            verb = self.rng.choice(["要买", "需要", "想要"])
            return f"{subject}{verb}{self._ticket_description(person)}"
        subject = self.rng.choice(subjects)
        verb = self.rng.choice(verbs)
        return f"{subject} {verb} {self._ticket_description(person)}"

    def _group_nouns(self, count: int) -> list[str]:
        if self.language == "en":
            return ["colleagues", "of us", "people", "travelers"]
        if self.language == "cs":
            if count in [2, 3, 4]:
                return ["kolegové", "lidi", "cestující"]
            return ["kolegů", "lidí", "cestujících"]
        if self.language == "es":
            return ["compañeros", "de nosotros", "personas", "viajeros"]
        return ["位同事", "位旅客", "个人"]  # zh

    def _describe_ticket_type_group(self, members: list[tuple[int, dict]], ticket_type: str, includes_first: bool, total_people: int) -> str:
        n = len(members)
        group_nouns = self._group_nouns(n)
        first_person = False

        if self.language == "cs":
            is_return = ticket_type == "return"
            if n == 1:
                ticket_type = "zpáteční" if is_return else "jednosměrnou"
                ticket_noun = "jízdenku"
            else:
                ticket_type = "zpáteční" if is_return else "jednosměrné"
                ticket_noun = "jízdenky"
        elif self.language == "es":
            ticket_type = "de ida y vuelta" if ticket_type == "return" else "de ida"
        elif self.language == "zh":
            ticket_type = "往返" if ticket_type == "return" else "单程"

        if n == total_people and total_people == 2:
            if self.language == "en":
                group_start = "both"
            elif self.language == "cs":
                group_start = "oba"
            elif self.language == "es":
                group_start = "ambos"
            elif self.language == "zh":
                group_start = "两人"
        elif n == total_people and total_people > 2:
            if self.language == "en":
                group_start = "all of them"
            elif self.language == "cs":
                group_start = "všichni"
            elif self.language == "es":
                group_start = "todos"
            elif self.language == "zh":
                group_start = "所有人"
        elif includes_first:
            if n == 2:
                if self.language == "en":
                    group_start = self.rng.choice(["my colleague and I", "a friend and I", "two of us"])
                elif self.language == "cs":
                    group_start = self.rng.choice(["já a můj kolega", "moje kamarádka a já", "dva z nás"])
                    first_person = "já" in group_start
                elif self.language == "es":
                    group_start = self.rng.choice(["mi compañero y yo", "un amigo y yo", "dos de nosotros"])
                elif self.language == "zh":
                    group_start = self.rng.choice(["我和一位同事", "我和一位朋友", "我们俩"])
            else:
                sep = "" if self.language == "zh" else " "
                noun = self.rng.choice(group_nouns)
                if self.language == "es":
                    noun = "de nosotros"
                group_start = f"{number_to_word(n, self.language)}{sep}{noun}"
        else:
            sep = "" if self.language == "zh" else " "
            group_start = f"{number_to_word(n, self.language)}{sep}{self.rng.choice(group_nouns)}"

        if self.language == "es":
            first_person = includes_first

        if self.language == "en":
            verbs = ["are buying", "need", "want"]
        elif self.language == "cs":
            if first_person:
                verbs = ["potřebujeme", "budeme chtít"]
            elif n in [2, 3, 4] or group_start in ["oba", "všichni"]:
                verbs = ["potřebují", "budou chtít"]
            else:
                verbs = ["potřebuje", "bude chtít"]
        elif self.language == "es":
            if first_person:
                verbs = ["vamos a comprar", "necesitamos", "queremos"]
            else:
                verbs = ["van a comprar", "necesitan", "quieren"]
        elif self.language == "zh":
            verbs = ["要买", "需要", "想要"]

        verb = self.rng.choice(verbs)

        if self.language == "en":
            base_desc = f"{group_start} {verb} {ticket_type} tickets"
        elif self.language == "cs":
            base_desc = f"{group_start} {verb} {ticket_type} {ticket_noun}"
        elif self.language == "es":
            base_desc = f"{group_start} {verb} billetes {ticket_type}"
        elif self.language == "zh":
            base_desc = f"{group_start}{verb}{ticket_type}票"

        first_class_members = [(i, p) for i, p in members if p["first_class"]]
        standard_class_members = [(i, p) for i, p in members if not p["first_class"]]

        all_same_class = len(first_class_members) == 0 or len(standard_class_members) == 0
        all_same_discount = len(set(p["discount"] for i, p in members)) == 1

        if all_same_class and all_same_discount:
            is_first_class = len(first_class_members) > 0
            discount = members[0][1]["discount"]
            if self.language == "en":
                quantifier = "both" if n == 2 else "all"
            elif self.language == "cs":
                quantifier = "oba" if n == 2 else "všichni"
            elif self.language == "es":
                quantifier = "ambos" if n == 2 else "todos"

            if self.language == "zh":
                if is_first_class and discount > 0:
                    base_desc += f"，都是一等座，享{int(discount * 100)}%折扣"
                elif is_first_class:
                    base_desc += "，都是一等座"
                elif discount > 0:
                    base_desc += f"，都享{int(discount * 100)}%折扣"
            elif is_first_class:
                base_desc += ", " + {
                    "en": f"{quantifier} of them first class",
                    "cs": f"{quantifier} z nich první třídu",
                    "es": f"{quantifier} de primera clase",
                }[self.language]
                if discount > 0:
                    base_desc += " " + self._discount_phrase(discount, plural=True)
            elif discount > 0:
                base_desc += f", {quantifier} {self._discount_phrase(discount, plural=True)}"
            return base_desc

        class_descriptions_with_priority = []
        multiple_class_groups = len(first_class_members) > 0 and len(standard_class_members) > 0

        for class_members, class_type in [(first_class_members, "first class"), (standard_class_members, None)]:
            if not class_members:
                continue
            desc = self._describe_class_group(class_members, n, class_type, multiple_class_groups)
            if desc:
                has_breakdown = len(set(p["discount"] for _, p in class_members)) > 1
                class_descriptions_with_priority.append((has_breakdown, desc))

        class_descriptions_with_priority.sort(key=lambda x: x[0])
        class_descriptions = [desc for _, desc in class_descriptions_with_priority]

        if class_descriptions:
            sep = "，" if self.language == "zh" else ", "
            if len(class_descriptions) == 1:
                return base_desc + sep + class_descriptions[0]
            if self.language == "en":
                and_conjunction = ", and "
            elif self.language == "cs":
                and_conjunction = " a "
            elif self.language == "es":
                and_conjunction = " y "
            elif self.language == "zh":
                and_conjunction = "，以及"
            return base_desc + sep + sep.join(class_descriptions[:-1]) + and_conjunction + class_descriptions[-1]

        return base_desc

    def _describe_class_group(self, class_members: list[tuple[int, dict]], total_n: int, class_type: str, multiple_class_groups: bool) -> str | None:
        n = len(class_members)

        discount_groups: dict[float, list] = defaultdict(list)
        for i, p in class_members:
            discount_groups[p["discount"]].append((i, p))

        if self.language == "cs":
            class_type = "první třídy" if class_type else "druhé třídy"
        elif self.language == "es":
            class_type = "de primera clase" if class_type else "de clase turista"
        elif self.language == "zh":
            class_type = "一等座" if class_type else "二等座"

        if n == 1:
            if class_type:
                if self.language == "en":
                    return f"one {class_type}" + self._add_discount_if_any(class_members[0][1]["discount"])
                elif self.language == "cs":
                    return f"jednu do {class_type}" + self._add_discount_if_any(class_members[0][1]["discount"])
                elif self.language == "es":
                    return f"uno {class_type}" + self._add_discount_if_any(class_members[0][1]["discount"])
                elif self.language == "zh":
                    return f"一张{class_type}" + self._add_discount_if_any(class_members[0][1]["discount"])
            else:
                # English only: other languages always name the class (see above).
                if multiple_class_groups:
                    ticket_class = self.rng.choice(["standard class", "regular class"])
                    return f"one {ticket_class}" + self._add_discount_if_any(class_members[0][1]["discount"])
                else:
                    if class_members[0][1]["discount"] > 0:
                        pct = int(class_members[0][1]['discount'] * 100)
                        return f"one with a {pct}% discount"
                    return None
        else:
            if multiple_class_groups:
                if class_type:
                    if self.language == "zh":
                        ref = f"{number_to_word(n, self.language)}张"
                    else:
                        ref = number_to_word(n, language=self.language, gender="f")
                else:
                    # English only (see above).
                    ticket_type = self.rng.choice(["standard tickets", "regular tickets"])
                    ref = f"{number_to_word(n, language=self.language, gender='f')} {ticket_type}"
            else:
                if n == total_n:
                    if self.language == "en":
                        ref = "both of them" if n == 2 else "all of them"
                    elif self.language == "cs":
                        ref = "obě" if n == 2 else "všechny"
                    elif self.language == "es":
                        ref = "ambos" if n == 2 else "todos"
                    elif self.language == "zh":
                        ref = "全部"
                else:
                    if self.language == "en":
                        ref = f"{number_to_word(n, self.language)} of them"
                    elif self.language == "cs":
                        ref = f"{number_to_word(n, self.language)} z nich"
                    elif self.language == "es":
                        ref = f"{number_to_word(n, self.language)} de ellos"
                    elif self.language == "zh":
                        ref = f"{number_to_word(n, self.language)}张"

            if class_type:
                if self.language == "en":
                    base = f"{ref} {class_type}"
                if self.language == "cs":
                    base = f"{ref} do {class_type}"
                if self.language == "es":
                    base = f"{ref} {class_type}"
                if self.language == "zh":
                    base = f"{ref}{class_type}"
            else:
                base = ref

            if len(discount_groups) == 1:
                discount = list(discount_groups.keys())[0]
                if discount > 0:
                    if self.language == "zh":
                        return f"{base}，享{int(discount * 100)}%折扣"
                    quantifier = {"en": ("both", "all"), "cs": ("obě", "všechny"), "es": ("ambos", "todos")}[self.language]
                    return f"{base}, {quantifier[0] if n == 2 else quantifier[1]} {self._discount_phrase(discount, plural=True)}"
                return base

            discount_descs = []
            count = 0
            for discount, disc_members in sorted(discount_groups.items(), reverse=True):
                disc_count = len(disc_members)
                if disc_count == 1:
                    if count == 0:
                        ref_inner = {"en": "one", "cs": "jednu", "es": "uno", "zh": "一张"}[self.language]
                    elif count == 1 and n == 2:
                        ref_inner = {"en": "the other", "cs": "další", "es": "el otro", "zh": "另一张"}[self.language]
                    else:
                        ref_inner = self.rng.choice({
                            "en": ["another", "one"],
                            "cs": ["další", "jednu"],
                            "es": ["otro", "uno"],
                            "zh": ["一张", "另一张"],
                        }[self.language])

                    if self.language == "zh":
                        discount_descs.append(
                            f"{ref_inner}享{int(discount * 100)}%折扣" if discount > 0 else f"{ref_inner}无折扣")
                    else:
                        discount_descs.append(f"{ref_inner} {self._discount_phrase(discount)}")
                else:
                    if self.language == "zh":
                        count_word = number_to_word(disc_count, self.language)
                        discount_descs.append(
                            f"{count_word}张享{int(discount * 100)}%折扣" if discount > 0 else f"{count_word}张无折扣")
                    else:
                        count_word = number_to_word(disc_count, self.language, gender="f")
                        discount_descs.append(f"{count_word} {self._discount_phrase(discount, plural=True)}")
                count += disc_count

            if discount_descs:
                if self.language == "zh":
                    return f"{base}（{'，'.join(discount_descs)}）"
                if multiple_class_groups or class_type:
                    return f"{base} - {', '.join(discount_descs)}"
                return ', '.join(discount_descs)
            return base

    def _generate_person_descriptions(self, people: list[dict]) -> str:
        num_people = len(people)

        ticket_type_groups: dict[str, list] = defaultdict(list)
        for i, person in enumerate(people):
            ticket_type_groups[person["ticket_type"]].append((i, person))

        sentences = []
        processed = set()

        first_person_ticket_type = people[0]["ticket_type"]
        first_person_group = ticket_type_groups[first_person_ticket_type]

        if len(first_person_group) == 1:
            first_desc = self._describe_person_simple(people[0])
            sentences.append(first_desc)
            processed.add(0)

        ticket_types = ["return", "one-way"]
        if first_person_ticket_type == "one-way":
            ticket_types = ["one-way", "return"]

        for ticket_type in ticket_types:
            if ticket_type not in ticket_type_groups:
                continue

            group_members = ticket_type_groups[ticket_type]
            unprocessed = [(i, p) for i, p in group_members if i not in processed]

            if len(unprocessed) == 0:
                continue
            elif len(unprocessed) == 1:
                i, person = unprocessed[0]
                desc = self._describe_single_person(person)
                sentences.append(desc)
                processed.add(i)
            else:
                includes_first = 0 in [i for i, _ in unprocessed]
                desc = self._describe_ticket_type_group(unprocessed, ticket_type, includes_first, num_people)
                sentences.append(desc)
                processed.update([i for i, _ in unprocessed])

        if self.language == "zh":
            return "".join(sent.strip() + "。" for sent in sentences)

        formatted_sentences = []
        for sent in sentences:
            sent = sent.strip()
            if not sent.endswith('.'):
                sent += '.'
            if sent and sent[0].islower():
                sent = sent[0].upper() + sent[1:]
            formatted_sentences.append(sent)

        return " ".join(formatted_sentences)


class TrainSunsetGenerator(BenchmarkGenerator):
    BASELINE_PROMPTS = {
        "en": "Given the list of trains in JSON format below, what time is the last departure that will get me to {destination_name} before sunset?\n\nCurrent date is {date} and current time is {now}. Sunset time is {sunset}.\n\nTrains:\n{trains_json}",
        "cs": "Na základě níže uvedeného seznamu vlaků ve formátu JSON, v kolik odjíždí poslední vlak, který mě dopraví do {destination_name} před západem slunce?\n\nDnešní datum je {date} a aktuální čas je {now}. Čas západu slunce je {sunset}.\n\nVlaky:\n{trains_json}",
        "es": "Dada la lista de trenes en formato JSON a continuación, ¿a qué hora es el último tren que me llevaría a {destination_name} antes del atardecer?\n\nLa fecha actual es {date} y la hora actual es {now}. La hora de la puesta de sol es {sunset}.\n\nTrenes:\n{trains_json}",
        "zh": "根据以下 JSON 格式的火车列表，最晚哪班车可以让我在日落前到达{destination_name}？\n\n当前日期是{date}，当前时间是{now}。日落时间是{sunset}。\n\n火车：\n{trains_json}",
    }

    CITY_COORDINATES = {
        "peterborough": (52.5726, -0.2427),
        "london liverpool street": (51.5182, -0.0814),
        "ely": (52.3990, 0.2620),
        "cambridge": (52.2055, 0.1187),
        "kings lynn": (52.7539, 0.3955),
        "bishops stortford": (51.8773, 0.1511),
        "stansted airport": (51.8900, 0.2615),
        "london kings cross": (51.5074, -0.1278),
        "stevenage": (51.9017, -0.2027),
        "leicester": (52.6362, -1.1332),
        "broxbourne": (51.7466, -0.0191),
        "norwich": (52.6286, 1.2924),
        "birmingham new street": (52.4776, -1.8987),
    }

    def generate(self, dialogue_template: list[dict] | None = None) -> dict | None:
        train_db = self._load_db("train_db")

        departure_hours_before_sunset = self.rng.integers(1, 5)

        current_date = self._random_date()
        current_time = self._random_time()
        offset_hours = int(departure_hours_before_sunset + 1)

        train_schema = train_db.get_schema()
        departure_value = str(self.rng.choice(train_schema["departure"]["enum"], size=1, replace=False)[0])
        destination_stations = {train.destination for train in train_db.query(departure=departure_value, weekday=current_date.strftime("%A").lower())}
        destination_value = self.rng.choice(sorted(destination_stations), size=1, replace=False)[0]
        trains = train_db.query(departure=departure_value, destination=destination_value, weekday=current_date.strftime("%A").lower())

        # Compute sunset time for the date and location
        latitude, longitude = self.CITY_COORDINATES[destination_value]
        city = LocationInfo("Cambridge", "England", "Europe/London", latitude, longitude)
        sunset = sun(city.observer, date=current_date, tzinfo=city.timezone)
        sunset_time = sunset["sunset"]

        # Randomly select earliest departure time
        departure_offset_minutes = int(self.rng.choice(range(0, 60, 5)))
        earliest_departure_time = sunset_time - datetime.timedelta(hours=offset_hours, minutes=departure_offset_minutes)

        # Randomly select current time
        current_time_min_hour = 5
        current_time_offset_minutes = int(self.rng.choice(range(0, 60, 5)))
        current_time_max_hour = (earliest_departure_time - datetime.timedelta(hours=1, minutes=current_time_offset_minutes)).hour
        current_time_hour = self.rng.integers(current_time_min_hour, current_time_max_hour)
        current_time_minute = self.rng.integers(0, 60)
        current_time = datetime.time(current_time_hour, current_time_minute, 0)

        sunset_time = sunset_time.time()
        earliest_departure_time = earliest_departure_time.time()
        earliest_departure_time = datetime.time(
            earliest_departure_time.hour,
            earliest_departure_time.minute // 5 * 5,
            0
        )

        all_trains = train_db.query(
            destination=destination_value,
            departure=departure_value,
            leave_after=earliest_departure_time.isoformat("minutes"),
            weekday=current_date.strftime("%A").lower(),
        )

        all_trains = [
            train
            for train in all_trains
            if train.leave_at >= earliest_departure_time
        ]

        matching_trains = [
            train
            for train in all_trains
            if train.arrive_by <= sunset_time
            and train.leave_at.hour < train.arrive_by.hour
        ]
        if not matching_trains:
            return None

        last_departure_time = max(train.leave_at for train in matching_trains)

        all_trains_list = [train.to_dict() for train in all_trains]

        destination_name = capitalize_name(destination_value)
        now = current_time.isoformat('minutes')
        sunset = sunset_time.isoformat('minutes')
        prompt = self.BASELINE_PROMPTS[self.language].format(
            destination_name=destination_name,
            date=current_date.isoformat(),
            now=now,
            sunset=sunset,
            trains_json=json.dumps(all_trains_list),
        )

        tool_call_trains, tool_response_trains = self._tool_exchange(
            "search_trains", {"departure": departure_value, "destination": destination_value, "weekday": current_date.strftime("%A").lower()},
            json.dumps(all_trains_list))

        departure_capitalized = localize_departure(departure_value, self.language)
        destination_capitalized = capitalize_name(destination_value)

        placeholders = {
            "tool_call_trains": tool_call_trains,
            "tool_response_trains": tool_response_trains,
        }
        template_vars = {
            "departure": departure_capitalized,
            "destination": destination_capitalized,
            "earliest_departure_time": earliest_departure_time.isoformat("minutes"),
            "found_trains_phrase": found_trains_phrase(len(all_trains_list), self.language),
        }
        rendered_messages = self._render_dialogue(dialogue_template, placeholders, template_vars)

        return {
            "prompt_baseline": prompt,
            "messages_dialogue": rendered_messages,
            "target": last_departure_time.isoformat("minutes"),
            "parameters": {
                "current_date": current_date.isoformat(),
                "current_time": current_time.isoformat("minutes"),
                "trains_params": {
                    "departure": departure_value,
                    "destination": destination_value,
                    "weekday": current_date.strftime("%A").lower(),
                    "leave_after": earliest_departure_time.isoformat("minutes"),
                },
                "sunset_time": sunset_time.isoformat("minutes"),
                "all_trains": all_trains_list,
            },
        }


class RestaurantOpenTimeGenerator(BenchmarkGenerator):
    BASELINE_PROMPTS = {
        "en": "Given the list of restaurants in JSON format below, which of them are open on {weekday} {time_specification}?\n\nRestaurants:\n{restaurants}",
        "cs": "Na základě níže uvedeného seznamu restaurací ve formátu JSON, které z nich jsou otevřené {weekday} {time_specification}?\n\nRestaurace:\n{restaurants}",
        "es": "Dada la lista de restaurantes en formato JSON a continuación, ¿cuáles de ellos están abiertos el {weekday} {time_specification}?\n\nRestaurantes:\n{restaurants}",
        "zh": "根据以下 JSON 格式的餐厅列表，其中哪些餐厅{weekday}{time_specification}？\n\n餐厅：\n{restaurants}",
    }

    INTERVAL_RELATIONS = [
        "equals",
        "starts",
        "finishes",
        "precedes",
        "is_preceded_by",
        "meets",
        "is_met_by",
        "contains",
        "during",
        "overlaps",
        "is_overlapped_by",
        "is_started_by",
        "is_finished_by",
    ]

    def generate(self, dialogue_template: list[dict] | None = None) -> dict:
        restaurant_db = self._load_db("restaurant_db")

        current_date = self._random_date()
        current_time = self._random_time()

        num_restaurants = 0
        while num_restaurants < 2:
            restaurant = self.rng.choice(restaurant_db.query(), size=1, replace=False)[0]
            food_value = restaurant.food
            area_value = restaurant.area
            restaurants_area = restaurant_db.query(food=food_value, area=area_value)
            num_restaurants = len(restaurants_area)

        # Randomly select interval relation
        min_start_hour = 5
        max_start_hour = 21
        interval_relation = str(self.rng.choice(self.INTERVAL_RELATIONS, size=1, replace=False)[0])
        restaurant_with_matching_hours = self.rng.choice(restaurants_area, size=1, replace=False)[0]

        # Randomly select weekday
        weekday = self.rng.choice(list(restaurant_with_matching_hours.openhours.keys()), size=1, replace=False)[0]

        opening_time = datetime.time.fromisoformat(restaurant_with_matching_hours.openhours[weekday]["open"])
        closing_time = datetime.time.fromisoformat(restaurant_with_matching_hours.openhours[weekday]["close"])

        query = self._build_query(
            interval_relation,
            opening_time, closing_time,
            min_start_hour, max_start_hour,
        )

        matching_restaurants_list = [
            restaurant.to_dict()
            for restaurant in restaurants_area
            if self._open_hours_match(query, restaurant.openhours, weekday)
        ]
        matching_restaurants_overlap_list = [
            restaurant.to_dict()
            for restaurant in restaurants_area
            if self._open_hours_match(query, restaurant.openhours, weekday, strict=False)
        ]
        all_restaurants_list = [restaurant.to_dict() for restaurant in restaurants_area]

        query["hours"] = {key: hour.isoformat("minutes") for key, hour in query["hours"].items()}
        restaurant_params = {
            "area": area_value.value,
            "food": food_value,
            "weekday": weekday,
            "query": query,
        }

        query_start, query_end = query["hours"]["start"], query["hours"]["end"]
        strict_overlap = len(matching_restaurants_list) > 0
        matching_restaurants = matching_restaurants_list if strict_overlap else matching_restaurants_overlap_list
        if self.language == "en":
            strict_overlap_specification = "for the entire time " if strict_overlap else "for at least an hour "
            time_specification = f"{strict_overlap_specification}between {query_start} and {query_end}"
        elif self.language == "cs":
            strict_overlap_specification = "po celou dobu " if strict_overlap else "aspoň hodinu "
            time_specification = f"{strict_overlap_specification}mezi {query_start} a {query_end}"
        elif self.language == "es":
            strict_overlap_specification = "de forma ininterrumpida " if strict_overlap else "al menos una hora "
            time_specification = f"{strict_overlap_specification}entre las {query_start} y las {query_end}"
        elif self.language == "zh":
            if strict_overlap:
                time_specification = f"在{query_start}到{query_end}之间全程营业"
            else:
                time_specification = f"在{query_start}到{query_end}之间至少营业一小时"

        weekday_localized = localize_weekday(weekday, self.language)
        prompt = self.BASELINE_PROMPTS[self.language].format(
            weekday=weekday_localized,
            time_specification=time_specification,
            restaurants=all_restaurants_list,
        )

        tool_call_restaurant, tool_response_restaurant = self._tool_exchange(
            "search_restaurants", {"food": food_value, "area": area_value.value},
            json.dumps(all_restaurants_list))

        area_adj = self._area_adj(area_value.value)
        if self.language == "es":
            area_localized = area_adj
        elif self.language == "zh":
            area_localized = area_adj + "地区"
        else:
            area_localized = area_value.value

        num_restaurants = len(all_restaurants_list)

        placeholders = {
            "tool_call_restaurant": tool_call_restaurant,
            "tool_response_restaurant": tool_response_restaurant,
        }
        template_vars = {
            "food": localize_food_type(food_value, self.language, count=1),
            "food_counted": localize_food_type(food_value, self.language, num_restaurants),
            "num_restaurants": number_to_word(num_restaurants, language=self.language, gender="f"),
            "area": area_localized,
            "area_adj": area_adj,
            "weekday": weekday_localized,
            "time_specification": time_specification,
        }
        if self.language == "cs":  # only the Czech templates use it
            template_vars["restaurants_noun"] = cs_plural(
                num_restaurants, "restauraci", "restaurace", "restaurací")
        rendered_messages = self._render_dialogue(dialogue_template, placeholders, template_vars)

        return {
            "prompt_baseline": prompt,
            "messages_dialogue": rendered_messages,
            "target": [restaurant["name"] for restaurant in matching_restaurants],
            "parameters": {
                "current_date": current_date.isoformat(),
                "current_time": current_time.isoformat("minutes"),
                "restaurant_params": restaurant_params,
                "strict_overlap": strict_overlap,
                "reference_restaurant": restaurant_with_matching_hours.to_dict(),
                "all_restaurants": all_restaurants_list,
            },
        }

    @staticmethod
    def _hours_between(t1: datetime.time, t2: datetime.time) -> float:
        return (
            datetime.datetime.combine(datetime.date.min, t2) -
            datetime.datetime.combine(datetime.date.min, t1)
        ).total_seconds() / 3600

    @staticmethod
    def _hours_to_midnight(t: datetime.time) -> float:
        return 24.0 - RestaurantOpenTimeGenerator._hours_between(datetime.time(0, 0), t)

    def _open_hours_match(self, query: dict, openhours: dict, weekday: str, strict: bool = True) -> bool:
        if weekday not in openhours:
            return False
        query_hours = query["hours"]
        restaurant_hours = {k: datetime.time.fromisoformat(v) for k, v in openhours[weekday].items()}

        query_start = query_hours["start"]
        query_end = query_hours["end"]
        rest_open = restaurant_hours["open"]
        rest_close = restaurant_hours["close"]

        query_crosses = query_start > query_end
        rest_crosses = rest_open > rest_close

        # Case 1: Neither crosses midnight
        if not query_crosses and not rest_crosses:
            if strict:
                return query_start >= rest_open and query_end <= rest_close
            overlap_start = max(query_start, rest_open)
            overlap_end = min(query_end, rest_close)
            if overlap_start >= overlap_end:
                return False
            return self._hours_between(overlap_start, overlap_end) >= 1.0

        # Case 2: Query crosses midnight, restaurant doesn't
        elif query_crosses and not rest_crosses:
            if strict:
                return False
            total = 0.0
            # Evening overlap
            if rest_close > query_start:
                evening_start = max(rest_open, query_start)
                if evening_start < rest_close:
                    total += self._hours_between(evening_start, rest_close)
            # Morning overlap
            if rest_open < query_end:
                morning_end = min(rest_close, query_end)
                if rest_open < morning_end:
                    total += self._hours_between(rest_open, morning_end)
            return total >= 1.0

        # Case 3: Restaurant crosses midnight, query doesn't
        elif rest_crosses and not query_crosses:
            if strict:
                in_evening = query_start >= rest_open and query_end >= rest_open
                in_morning = query_start <= rest_close and query_end <= rest_close
                return in_evening or in_morning
            total = 0.0
            # Evening overlap with [rest_open, 24:00)
            if query_end > rest_open:
                evening_start = max(query_start, rest_open)
                if evening_start < query_end:
                    total += self._hours_between(evening_start, query_end)
            # Morning overlap with [00:00, rest_close]
            if query_start < rest_close:
                morning_end = min(query_end, rest_close)
                if query_start < morning_end:
                    total += self._hours_between(query_start, morning_end)
            return total >= 1.0

        # Case 4: Both cross midnight
        else:
            if strict:
                return rest_open <= query_start and rest_close >= query_end
            evening_start = max(rest_open, query_start)
            morning_end = min(rest_close, query_end)
            total = self._hours_to_midnight(evening_start) + self._hours_between(datetime.time(0, 0), morning_end)
            return total >= 1.0

    def _rand_hour(self, low: int, high: int) -> int:
        return int(self.rng.integers(low, high)) % 24

    def _rand_quarter_time(self, hour: int) -> datetime.time:
        return datetime.time(hour, self._rand_quarter())

    def _rand_minute_at_least_1h_before(self, hour: int, ref: datetime.time) -> int:
        if hour == ref.hour - 1:
            return self.rng.choice([x for x in [0, 15, 30, 45] if x <= ref.minute])
        return self._rand_quarter()

    def _rand_minute_at_least_1h_after(self, hour: int, ref: datetime.time) -> int:
        if hour == ref.hour + 1 or (ref.hour >= 23 and hour == (ref.hour + 1) % 24):
            return self.rng.choice([x for x in [0, 15, 30, 45] if x >= ref.minute])
        return self._rand_quarter()

    def _build_query(
        self,
        relation: str,
        opening_time: datetime.time,
        closing_time: datetime.time,
        min_start_hour: int,
        max_start_hour: int,
    ) -> dict:
        o, c = opening_time, closing_time

        if relation == "equals":
            start, end = o, c

        elif relation == "starts":
            eh = self._rand_hour(o.hour + 1, c.hour - 1)
            end = datetime.time(eh, self._rand_minute_at_least_1h_after(eh, o))
            start = o

        elif relation == "finishes":
            sh = self._rand_hour(o.hour + 1, c.hour - 1)
            start = datetime.time(sh, self._rand_minute_at_least_1h_before(sh, c))
            end = c

        elif relation == "precedes":
            eh = self._rand_hour(max(min_start_hour + 2, o.hour - 3), o.hour - 1)
            em = self._rand_quarter()
            end = datetime.time(eh, em)
            sh = self._rand_hour(min_start_hour, eh - 1)
            if sh == eh:
                choices = [x for x in [0, 15, 30, 45, 60] if x < em]
            elif eh == sh + 1:
                choices = [x for x in [0, 15, 30, 45] if x <= em]
            else:
                choices = [0, 15, 30, 45]
            sm = self.rng.choice(choices)
            start = datetime.time(sh, sm)

        elif relation == "is_preceded_by":
            sh = self._rand_hour(c.hour + 1, max(c.hour + 3, max_start_hour))
            sm = self._rand_quarter()
            start = datetime.time(sh, sm)
            eh = self._rand_hour(sh + 1, sh + 3)
            end = self._random_end_time(sh, sm, eh)

        elif relation == "meets":
            sh = self._rand_hour(min_start_hour, o.hour - 1)
            start = datetime.time(sh, self._rand_minute_at_least_1h_before(sh, o))
            end = o

        elif relation == "is_met_by":
            eh = self._rand_hour(c.hour + 1, c.hour + 3)
            end = datetime.time(eh, self._rand_minute_at_least_1h_after(eh, c))
            start = c

        elif relation == "contains":
            sh = self._rand_hour(min_start_hour, o.hour - 1)
            sm = self._rand_quarter()
            start = datetime.time(sh, sm)
            eh = self._rand_hour(c.hour + 1, c.hour + 3)
            end = self._random_end_time(sh, sm, eh)

        elif relation == "during":
            sh = self._rand_hour(o.hour, c.hour - 2)
            sm = self._rand_quarter()
            start = datetime.time(sh, sm)
            eh = self._rand_hour(sh + 1, c.hour - 1)
            end = self._random_end_time(sh, sm, eh)

        elif relation == "overlaps":
            sh = self._rand_hour(min_start_hour, o.hour - 1)
            sm = self._rand_quarter()
            start = datetime.time(sh, sm)
            eh = self._rand_hour(o.hour + 1, c.hour - 1)
            end = self._random_end_time(sh, sm, eh)

        elif relation == "is_overlapped_by":
            sh = self._rand_hour(o.hour + 1, c.hour - 1)
            sm = self._rand_quarter()
            start = datetime.time(sh, sm)
            eh = self._rand_hour(c.hour + 1, c.hour + 3)
            end = self._random_end_time(sh, sm, eh)

        elif relation == "is_started_by":
            eh = self._rand_hour(c.hour + 1, c.hour + 3)
            end = self._rand_quarter_time(eh)
            start = o

        elif relation == "is_finished_by":
            sh = self._rand_hour(min_start_hour, o.hour - 1)
            start = self._rand_quarter_time(sh)
            end = c

        else:
            raise ValueError(f"Invalid interval relation: {relation}")

        return {
            "operator": "between",
            "relation": relation,
            "hours": {"start": start, "end": end},
        }


class TrainFrequencyGenerator(BenchmarkGenerator):
    BASELINE_PROMPTS = {
        "en": "Given the list of trains in JSON format below, what is the average time interval for departures between {start_time} and {end_time}?\n\nTrains:\n{train_json}",
        "cs": "Na základě níže uvedeného seznamu vlaků ve formátu JSON, jaký je průměrný interval odjezdů mezi {start_time} a {end_time}?\n\nVlaky:\n{train_json}",
        "es": "Dada la lista de trenes en formato JSON a continuación, ¿cuál es el intervalo medio de salidas entre las {start_time} y las {end_time}?\n\nTrenes:\n{train_json}",
        "zh": "根据以下 JSON 格式的火车列表，{start_time}到{end_time}之间，发车的平均间隔时间是多少？\n\n火车：\n{train_json}",
    }

    def generate(self, dialogue_template: list[dict] | None = None) -> dict | None:
        train_db = self._load_db("train_db-extended")

        current_date = self._random_date()
        current_time = self._random_time()

        train = self.rng.choice(train_db.query(), size=1, replace=False)[0]
        weekday = train.day.value
        departure = train.departure
        destination = train.destination

        # Get all trains for this route on this weekday
        trains = train_db.query(departure=departure, destination=destination, weekday=weekday)
        if len(trains) < 2:
            return None

        # Randomly select a query interval
        day_periods = trains[0].metadata["periods"]
        selected_period = self.rng.choice(day_periods, size=1, replace=False)[0]
        query_interval_start = datetime.time.fromisoformat(selected_period["start"])
        query_interval_end = datetime.time.fromisoformat(selected_period["end"])
        average_interval = selected_period["avg_interval_minutes"]
        trains_sorted = sorted(trains, key=lambda x: x.leave_at)

        trains_list = [train.to_dict() for train in trains_sorted]
        train_json = json.dumps(trains_list)

        start_time = query_interval_start.isoformat("minutes")
        end_time = query_interval_end.isoformat("minutes")
        if end_time == "23:59":
            end_time = {"en": "midnight", "cs": "půlnocí", "es": "doce de la noche", "zh": "午夜"}[self.language]

        prompt = self.BASELINE_PROMPTS[self.language].format(
            start_time=start_time, end_time=end_time, train_json=train_json)

        tool_call_trains, tool_response_trains = self._tool_exchange(
            "search_trains", {"departure": departure, "destination": destination, "weekday": weekday},
            train_json)

        departure_capitalized = localize_departure(departure, self.language)
        destination_capitalized = capitalize_name(destination)
        weekday_localized = localize_weekday(weekday, self.language)

        placeholders = {
            "tool_call_trains": tool_call_trains,
            "tool_response_trains": tool_response_trains,
        }
        template_vars = {
            "departure": departure_capitalized,
            "destination": destination_capitalized,
            "weekday": weekday_localized,
            "found_trains_phrase": found_trains_phrase(len(trains_list), self.language),
            "query_interval_start": start_time,
            "query_interval_end": end_time,
        }
        rendered_messages = self._render_dialogue(dialogue_template, placeholders, template_vars)

        return {
            "prompt_baseline": prompt,
            "messages_dialogue": rendered_messages,
            "target": average_interval,
            "parameters": {
                "current_date": current_date.isoformat(),
                "current_time": current_time.isoformat("minutes"),
                "trains_params": {
                    "departure": departure,
                    "destination": destination,
                    "weekday": weekday,
                },
                "all_trains": trains_list,
            },
        }


class DirectionalRelationsGenerator(BenchmarkGenerator):
    BASELINE_PROMPTS = {
        "en": "Given the restaurants and attractions in JSON format below, is {attraction_name} {direction} of {restaurant_name}?{units_info}\n\nRestaurants:\n{restaurants_set_json}\n\nAttractions:\n{attractions_set_json}",
        "cs": "Na základě níže uvedených restaurací a atrakcí ve formátu JSON, je {attraction_name} {direction} od {restaurant_name}?{units_info}\n\nRestaurace:\n{restaurants_set_json}\n\nAtrakce:\n{attractions_set_json}",
        "es": "Dados los restaurantes y las atracciones en formato JSON a continuación, ¿está {attraction_name} al {direction} de {restaurant_name}?{units_info}\n\nRestaurantes:\n{restaurants_set_json}\n\nAtracciones:\n{attractions_set_json}",
        "zh": "根据以下 JSON 格式的餐厅和景点信息，{attraction_name}在{restaurant_name}的{direction}吗？{units_info}\n\n餐厅：\n{restaurants_set_json}\n\n景点：\n{attractions_set_json}",
    }

    def generate(self, dialogue_template: list[dict] | None = None) -> dict:
        restaurant_db = self._load_db("restaurant_db")
        attraction_db = self._load_db("attraction_db")

        # Select a random restaurant
        restaurants_all = restaurant_db.query()
        restaurant = self.rng.choice(restaurants_all, size=1, replace=False)[0]

        restaurant_area = restaurant.area.value
        restaurant_food = restaurant.food
        restaurant_pricerange = restaurant.pricerange.value
        restaurants_set = restaurant_db.query(food=restaurant_food, area=restaurant_area)

        # Select a random attraction
        attractions_all = attraction_db.query()

        # Filter attractions with valid locations
        attractions_with_location = [a for a in attractions_all if a.area == restaurant.area and a.location is not None and restaurant.location is not None]
        if not attractions_with_location:
            raise ValueError("No attractions with valid locations found")

        attraction = self.rng.choice(attractions_with_location, size=1, replace=False)[0]

        # Select a random direction to ask about
        possible_directions = ['north', 'south', 'east', 'west']
        asked_direction = self.rng.choice(possible_directions, size=1, replace=False)[0]

        # Determine if the asked direction is correct
        is_correct = is_direction_correct(asked_direction, restaurant.location, attraction.location)

        restaurants_set_json = json.dumps([r.to_dict() for r in restaurants_set])
        attractions_set_json = json.dumps([attraction.to_dict()])

        # Question mirrors the corresponding directional_relations dialogue user turn.
        attraction_name = capitalize_name(attraction.name)
        restaurant_name = capitalize_name(restaurant.name)
        direction = localize_direction(asked_direction, self.language)
        prompt = self.BASELINE_PROMPTS[self.language].format(
            attraction_name=attraction_name,
            direction=direction,
            restaurant_name=restaurant_name,
            units_info=UNITS_INFO[self.language],
            restaurants_set_json=restaurants_set_json,
            attractions_set_json=attractions_set_json,
        )

        current_date = self._random_date()
        current_time = self._random_time()

        tomorrow_date = current_date + datetime.timedelta(days=1)
        tomorrow_weekday = tomorrow_date.strftime('%A').lower()

        if tomorrow_weekday in restaurant.openhours:
            opening_time = datetime.time.fromisoformat(restaurant.openhours[tomorrow_weekday]["open"])
            closing_time = datetime.time.fromisoformat(restaurant.openhours[tomorrow_weekday]["close"])
            latest_hour = max(opening_time.hour, closing_time.hour - 1)
            booking_hour = int(self.rng.integers(opening_time.hour, latest_hour + 1))
            booking_minute = self._rand_quarter()
            booking_time = datetime.time(booking_hour, booking_minute)
        else:
            booking_time = datetime.time(19, 0)

        tool_call_restaurant, tool_response_restaurant = self._tool_exchange(
            "search_restaurants", {"food": restaurant_food, "area": restaurant_area},
            restaurants_set_json)

        tool_call_booking, tool_response_booking = self._tool_exchange(
            "book_restaurant", {
                "restaurant_id": restaurant.id,
                "date": tomorrow_date.isoformat(),
                "time": booking_time.isoformat("minutes"),
                "num_people": 2,
            },
            json.dumps({"success": True, "message": "Restaurant booked successfully"}))

        tool_call_attraction, tool_response_attraction = self._tool_exchange(
            "search_attractions", {"name": attraction.name},
            attractions_set_json)

        restaurant_pricerange_word = localize_pricerange(restaurant_pricerange, self.language, gender="f")
        restaurant_area_adj = self._area_adj(restaurant_area)
        attraction_area_adj = self._area_adj(attraction.area.value)
        if attraction.entrance_fee == "free":
            if self.language == "en":
                attraction_fee_info = " The entrance is free of charge."
            elif self.language == "cs":
                attraction_fee_info = " Vstup je zdarma."
            elif self.language == "es":
                attraction_fee_info = " La entrada es gratuita."
            elif self.language == "zh":
                attraction_fee_info = "免费入场。"
        elif attraction.entrance_fee == "?":
            attraction_fee_info = ""
        else:
            fee = format_price(attraction.entrance_fee, self.language)
            if self.language == "en":
                attraction_fee_info = f" The entrance fee is {fee}."
            elif self.language == "cs":
                attraction_fee_info = f" Vstupné je {fee}."
            elif self.language == "es":
                attraction_fee_info = f" La entrada cuesta {fee}."
            elif self.language == "zh":
                attraction_fee_info = f"门票费用为{fee}。"

        num_restaurants = len(restaurants_set)
        if self.language == "cs":
            restaurants_noun = cs_plural(num_restaurants, "restauraci", "restaurace", "restaurací")
        elif self.language == "es":
            restaurants_noun = "restaurante" if num_restaurants == 1 else "restaurantes"
        else:
            restaurants_noun = "restaurant" if num_restaurants == 1 else "restaurants"

        if self.language == "es":
            num_restaurants_word = ("un" if num_restaurants == 1
                                    else number_to_word(num_restaurants, language=self.language))
        else:
            num_restaurants_word = number_to_word(num_restaurants, language=self.language, gender="f")

        placeholders = {
            "tool_call_restaurant": tool_call_restaurant,
            "tool_response_restaurant": tool_response_restaurant,
            "tool_call_booking": tool_call_booking,
            "tool_response_booking": tool_response_booking,
            "tool_call_attraction": tool_call_attraction,
            "tool_response_attraction": tool_response_attraction,
        }
        template_vars = {
            "restaurant_name": capitalize_name(restaurant.name),
            "restaurant_pricerange": restaurant_pricerange_word,
            "restaurant_food": localize_food_type(restaurant_food, self.language, count=1),
            "restaurant_food_counted": localize_food_type(restaurant_food, self.language, num_restaurants),
            "restaurant_food_sg": localize_food_type(restaurant_food, self.language, nominative_singular=True),
            "restaurant_area_adj": restaurant_area_adj,
            "restaurant_address": capitalize_name(restaurant.address),
            "num_restaurants": num_restaurants_word,
            "restaurants_noun": restaurants_noun,
            "booking_time": booking_time.isoformat('minutes'),
            "attraction_name": capitalize_name(attraction.name),
            "attraction_type": localize_attraction_type(attraction.type, self.language),
            "attraction_area_adj": attraction_area_adj,
            "attraction_address": capitalize_name(attraction.address),
            "asked_direction": direction,
            "attraction_fee_info": attraction_fee_info,
        }
        rendered_messages = self._render_dialogue(dialogue_template, placeholders, template_vars)

        return {
            "prompt_baseline": prompt,
            "messages_dialogue": rendered_messages,
            "target": is_correct,
            "parameters": {
                "current_date": current_date.isoformat(),
                "current_time": current_time.isoformat("minutes"),
                "restaurant_params": {
                    "area": restaurant_area,
                    "food": restaurant_food,
                },
                "selected_restaurant": restaurant.to_dict(),
                "selected_attraction": attraction.to_dict(),
                "booking_params": {
                    "date": tomorrow_date.isoformat(),
                    "time": booking_time.isoformat("minutes"),
                    "num_people": 2
                },
                "asked_direction": asked_direction,
            },
        }


class HotelRestaurantDistanceGenerator(BenchmarkGenerator):
    BASELINE_PROMPTS = {
        "en": "Given the hotels and restaurants in JSON format below, calculate the distance in meters from {hotel_name} to {restaurant_name}.{units_info}\n\nHotels:\n{hotels_set_json}\n\nRestaurants:\n{restaurants_set_json}",
        "cs": "Na základě níže uvedených hotelů a restaurací ve formátu JSON spočítej vzdálenost v metrech od {hotel_name} k {restaurant_name}.{units_info}\n\nHotely:\n{hotels_set_json}\n\nRestaurace:\n{restaurants_set_json}",
        "es": "Dados los hoteles y los restaurantes en formato JSON a continuación, calcula la distancia en metros desde {hotel_name} hasta {restaurant_name}.{units_info}\n\nHoteles:\n{hotels_set_json}\n\nRestaurantes:\n{restaurants_set_json}",
        "zh": "根据以下 JSON 格式的酒店和餐厅信息，计算从{hotel_name}到{restaurant_name}的距离（以米为单位）。{units_info}\n\n酒店：\n{hotels_set_json}\n\n餐厅：\n{restaurants_set_json}",
    }

    def generate(self, dialogue_template: list[dict] | None = None) -> dict:
        hotel_db = self._load_db("hotel_db")
        restaurant_db = self._load_db("restaurant_db")

        # Select a random hotel
        hotels_all = hotel_db.query()
        hotel = self.rng.choice(hotels_all, size=1, replace=False)[0]

        hotel_area = hotel.area.value
        hotel_pricerange = hotel.pricerange.value
        hotels_set = hotel_db.query(area=hotel_area, pricerange=hotel_pricerange)

        # Select random restaurant using weighted sampling based on distance from hotel
        restaurants_all = restaurant_db.query()

        # Calculate distances from hotel for all restaurants
        restaurant_distances = []
        for restaurant in restaurants_all:
            if restaurant.location is None or hotel.location is None:
                continue
            dist = distance_meters(restaurant.location, hotel.location)
            restaurant_distances.append((restaurant, dist))

        if not restaurant_distances:
            raise ValueError("No restaurants with valid locations found")

        restaurant_chosen, chosen_distance, _ = self._weighted_regional_sample(restaurant_distances)

        restaurant_area = restaurant_chosen.area.value
        restaurant_food = restaurant_chosen.food
        restaurants_set = restaurant_db.query(food=restaurant_food, area=restaurant_area)

        restaurants_set_json = json.dumps([r.to_dict() for r in restaurants_set])
        hotels_set_json = json.dumps([h.to_dict() for h in hotels_set])

        hotel_name = capitalize_name(hotel.name)
        restaurant_name = capitalize_name(restaurant_chosen.name)
        prompt = self.BASELINE_PROMPTS[self.language].format(
            hotel_name=hotel_name,
            restaurant_name=restaurant_name,
            units_info=UNITS_INFO[self.language],
            hotels_set_json=hotels_set_json,
            restaurants_set_json=restaurants_set_json,
        )

        tool_call_hotel, tool_response_hotel = self._tool_exchange(
            "search_hotels", {"pricerange": hotel_pricerange, "area": hotel_area},
            hotels_set_json)

        current_date = self._random_date()
        current_time = self._random_time()
        num_nights = int(self.rng.integers(2, 7))
        checkin_date = current_date + datetime.timedelta(days=1)
        checkout_date = current_date + datetime.timedelta(days=num_nights + 1)

        tool_call_booking, tool_response_booking = self._tool_exchange(
            "book_hotel", {
                "hotel_id": hotel.id,
                "rooms": [{
                    "checkin_date": checkin_date.isoformat(),
                    "checkout_date": checkout_date.isoformat(),
                    "room_type": "double",
                    "num_guests": 2,
                }],
            },
            json.dumps({"success": True, "message": "Hotel booked successfully"}))

        tool_call_restaurant, tool_response_restaurant = self._tool_exchange(
            "search_restaurants", {"food": restaurant_food, "area": restaurant_area},
            restaurants_set_json)

        if self.language in ("cs", "es", "zh"):
            hotel_pricerange_word = localize_pricerange(hotel_pricerange, self.language, gender="n")
            restaurant_pricerange_word = localize_pricerange(restaurant_chosen.pricerange.value, self.language, gender="f")
        else:
            hotel_pricerange_word = self._format_pricerange(hotel_pricerange)
            restaurant_pricerange_word = self._format_pricerange(restaurant_chosen.pricerange.value)
        hotel_area_adj = self._area_adj(hotel_area)
        restaurant_area_adj = self._area_adj(restaurant_area)

        stars_phrase = self._stars_phrase(hotel.stars)

        nights_noun = cs_plural(num_nights, "noc", "noci", "nocí")  # Czech templates only

        placeholders = {
            "tool_call_hotel": tool_call_hotel,
            "tool_response_hotel": tool_response_hotel,
            "tool_call_booking": tool_call_booking,
            "tool_response_booking": tool_response_booking,
            "tool_call_restaurant": tool_call_restaurant,
            "tool_response_restaurant": tool_response_restaurant,
        }
        template_vars = {
            "hotel_pricerange": hotel_pricerange_word,
            "hotel_area_adj": hotel_area_adj,
            "hotel_name": capitalize_name(hotel.name),
            "stars_phrase": stars_phrase,
            "hotel_type": localize_hotel_type(hotel.type, self.language),
            "hotel_address": capitalize_name(hotel.address),
            "num_nights": number_to_word(num_nights, language=self.language, gender="f"),
            "nights_noun": nights_noun,
            "restaurant_food": localize_food_type(restaurant_food, self.language, count=1),
            "restaurant_food_sg": localize_food_type(restaurant_food, self.language, nominative_singular=True),
            "restaurant_food_sg_m": localize_food_type(restaurant_food, self.language, masculine_singular=True),
            "restaurant_area_adj": restaurant_area_adj,
            "restaurant_name": capitalize_name(restaurant_chosen.name),
            "restaurant_pricerange": restaurant_pricerange_word,
            "restaurant_pricerange_acc": localize_pricerange(
                restaurant_chosen.pricerange.value, self.language, gender="f", case="acc"),
            "restaurant_pricerange_m": localize_pricerange(
                restaurant_chosen.pricerange.value, self.language, gender="m"),
            "restaurant_address": capitalize_name(restaurant_chosen.address),
        }
        rendered_messages = self._render_dialogue(dialogue_template, placeholders, template_vars)

        return {
            "prompt_baseline": prompt,
            "messages_dialogue": rendered_messages,
            "target": chosen_distance,
            "parameters": {
                "current_date": current_date.isoformat(),
                "current_time": current_time.isoformat("minutes"),
                "hotel_params": {
                    "area": hotel_area,
                    "pricerange": hotel_pricerange,
                },
                "selected_hotel": hotel.to_dict(),
                "restaurant_params": {
                    "area": restaurant_area,
                    "food": restaurant_food,
                },
                "selected_restaurant": restaurant_chosen.to_dict(),
            },
        }


class HotelAttractionWalkingOrderGenerator(BenchmarkGenerator):
    USER_QUESTIONS = {
        "en": "I want to visit {attractions}. I'll walk between them starting from the hotel and taking a taxi back from the last one. What order should I visit {them_word} in to minimize my walking distance?",
        "cs": "Chtěl bych navštívit {attractions}. Projdu se mezi nimi pěšky, vyrazím z hotelu a z posledního místa se vrátím taxíkem. V jakém pořadí bych je měl navštívit, abych minimalizoval vzdálenost, kterou projdu pěšky?",
        "es": "Quiero visitar {attractions}. Caminaré entre ellos saliendo del alojamiento y volveré en taxi desde el último. ¿En qué orden debería visitarlos para minimizar la distancia a pie?",
        "zh": "我想参观{attractions}。我打算从酒店出发步行游览，最后一个地方乘出租车回去。为了最短步行距离，我应该按什么顺序参观？",
    }

    BASELINE_PROMPTS = {
        "en": "I want to visit {attractions}. I'll walk between them starting from {hotel_name} and taking a taxi back from the last one. Given the hotels and attractions in JSON format below, what order should I visit {them_word} in to minimize my walking distance?{units_info}\n\nHotels:\n{hotels_set_json}\n\nAttractions:\n{attractions_set_json}",
        "cs": "Chtěl bych navštívit {attractions}. Projdu se mezi nimi pěšky, vyrazím z hotelu {hotel_name} a z posledního místa se vrátím taxíkem. Na základě níže uvedených hotelů a atrakcí ve formátu JSON, v jakém pořadí bych je měl navštívit, abych minimalizoval vzdálenost, kterou projdu pěšky?{units_info}\n\nHotely:\n{hotels_set_json}\n\nAtrakce:\n{attractions_set_json}",
        "es": "Quiero visitar {attractions}. Caminaré entre ellos saliendo de {hotel_name} y volveré en taxi desde el último. Dados los hoteles y las atracciones en formato JSON a continuación, ¿en qué orden debería visitarlos para minimizar la distancia a pie?{units_info}\n\nHoteles:\n{hotels_set_json}\n\nAtracciones:\n{attractions_set_json}",
        "zh": "我想参观{attractions}。我打算从{hotel_name}出发步行游览，最后一个地方乘出租车回去。根据以下 JSON 格式的酒店和景点信息，为了使总步行距离最短，我应该按什么顺序参观？{units_info}\n\n酒店：\n{hotels_set_json}\n\n景点：\n{attractions_set_json}",
    }

    USER_REQUEST_TEMPLATES_FIRST = [
        "Yes, can you tell me about {attr_name}?",
        "Yes, I'd like to know more about {attr_name}.",
        "Yes, what can you tell me about {attr_name}?",
        "Yes, I'm interested in {attr_name}.",
        "Yes, could you give me some information on {attr_name}?",
        "Yes, I want to learn about {attr_name}.",
        "Yes, can you provide details about {attr_name}?",
        "Yes, tell me about {attr_name}.",
        "Yes, I'd like information on {attr_name}.",
        "Yes, what do you know about {attr_name}?",
    ]
    
    USER_REQUEST_TEMPLATES_FIRST_CS = [
        "Ano, můžete mi říct něco o {attr_name}?",
        "Ano, rád bych se dozvěděl více o {attr_name}.",
        "Ano, co mi můžete říct o {attr_name}?",
        "Ano, zajímá mě {attr_name}.",
        "Ano, můžete mi dát nějaké informace o {attr_name}?",
        "Ano, chci se dozvědět o {attr_name}.",
        "Ano, můžete mi dát víc podrobností o {attr_name}?",
        "Ano, řekněte mi o {attr_name}.",
        "Ano, chtěl bych víc informací o {attr_name}.",
        "Ano, co víte o {attr_name}?",
    ]

    USER_REQUEST_TEMPLATES_ADDITIONAL_CS = [
        "Taky mě zajímá {attr_name}.",
        "Taky bych se rád dozvěděl něco o {attr_name}.",
        "Můžete mi taky říct něco o {attr_name}?",
        "A co {attr_name}?",
        "Taky se chci dozvědět více o {attr_name}.",
        "A {attr_name}?",
        "Mohli byste mi taky dát informace o {attr_name}?",
        "Taky bych chtěl víc detailů o {attr_name}.",
        "Řekněte mi taky něco o {attr_name}.",
        "Taky mě zajímá {attr_name}.",
    ]

    USER_REQUEST_TEMPLATES_ADDITIONAL = [
        "I'm also interested in {attr_name}.",
        "I'd also like to know about {attr_name}.",
        "Can you also tell me about {attr_name}?",
        "What about {attr_name}?",
        "I also want to learn about {attr_name}.",
        "And {attr_name}?",
        "Could you also give me information on {attr_name}?",
        "I'd also like details on {attr_name}.",
        "Tell me about {attr_name} as well.",
        "I'm also curious about {attr_name}.",
    ]

    USER_REQUEST_TEMPLATES_FIRST_ES = [
        "Sí, ¿podría decirme algo sobre {attr_name}?",
        "Sí, me gustaría saber más sobre {attr_name}.",
        "Sí, ¿qué me puede decir sobre {attr_name}?",
        "Sí, me interesa {attr_name}.",
        "Sí, ¿podría darme información sobre {attr_name}?",
        "Sí, quiero saber más sobre {attr_name}.",
        "Sí, ¿puede darme detalles sobre {attr_name}?",
        "Sí, cuénteme sobre {attr_name}.",
        "Sí, me gustaría información sobre {attr_name}.",
        "Sí, ¿qué sabe sobre {attr_name}?",
    ]

    USER_REQUEST_TEMPLATES_ADDITIONAL_ES = [
        "También me interesa {attr_name}.",
        "También me gustaría saber sobre {attr_name}.",
        "¿Puede decirme algo sobre {attr_name} también?",
        "¿Y {attr_name}?",
        "También quiero saber más sobre {attr_name}.",
        "¿Qué hay de {attr_name}?",
        "¿Podría darme información sobre {attr_name} también?",
        "Me gustarían más detalles sobre {attr_name}.",
        "Cuénteme sobre {attr_name} también.",
        "También tengo curiosidad por {attr_name}.",
    ]

    USER_REQUEST_TEMPLATES_FIRST_ZH = [
        "好的，您能告诉我关于{attr_name}的信息吗？",
        "好的，我想了解更多关于{attr_name}的信息。",
        "好的，您能介绍一下{attr_name}吗？",
        "好的，我对{attr_name}很感兴趣。",
        "好的，能给我提供一些关于{attr_name}的信息吗？",
        "好的，我想了解{attr_name}。",
        "好的，能告诉我{attr_name}的详细信息吗？",
        "好的，请介绍一下{attr_name}。",
        "好的，我想获取{attr_name}的信息。",
        "好的，您对{attr_name}有什么了解？",
    ]

    USER_REQUEST_TEMPLATES_ADDITIONAL_ZH = [
        "我也对{attr_name}很感兴趣。",
        "我还想了解{attr_name}。",
        "您也能介绍一下{attr_name}吗？",
        "{attr_name}怎么样？",
        "我还想了解一下{attr_name}。",
        "还有{attr_name}呢？",
        "能也给我一些关于{attr_name}的信息吗？",
        "我也想知道{attr_name}的详情。",
        "也请介绍一下{attr_name}。",
        "我对{attr_name}也很好奇。",
    ]

    def generate(self, dialogue_template: list[dict] | None = None) -> dict:
        hotel_db = self._load_db("hotel_db")
        attraction_db = self._load_db("attraction_db")

        hotels_all = hotel_db.query()
        hotel = self.rng.choice(hotels_all, size=1, replace=False)[0]
        hotel_area = hotel.area.value
        hotel_pricerange = hotel.pricerange.value
        hotels_set = hotel_db.query(area=hotel_area, pricerange=hotel_pricerange)

        attractions_all = attraction_db.query()
        attractions_with_location = [a for a in attractions_all if a.location is not None]

        if len(attractions_with_location) < 2:
            raise ValueError("Not enough attractions with valid locations")

        if hotel.location is None:
            raise ValueError("Hotel has no location")

        # Calculate distances from hotel for all attractions
        attraction_distances = [
            (attraction, distance_meters(attraction.location, hotel.location))
            for attraction in attractions_with_location
        ]

        # Randomly choose how many attractions to sample (between 2 and 4)
        num_attractions_to_sample = int(self.rng.choice([2, 3, 4], size=1)[0])

        selected_attractions, selected_distances = self._weighted_regional_sample(
            attraction_distances, n=num_attractions_to_sample
        )

        def walking_distance(order) -> float:
            """From the hotel through the attractions in `order` (the taxi ride back is not counted)."""
            stops = [hotel.location] + [attr.location for attr in order]
            return sum(distance_meters(a, b) for a, b in zip(stops, stops[1:]))

        optimal_order = [attr.name for attr in min(permutations(selected_attractions), key=walking_distance)]

        hotels_set_json = json.dumps([h.to_dict() for h in hotels_set])

        attractions_list_str = join_list([capitalize_name(attr.name) for attr in selected_attractions], self.language)
        if self.language == "cs":
            them_word = "je"
        elif self.language == "en":
            them_word = "them" if num_attractions_to_sample == 2 else "all of them"
        else:
            them_word = ""

        user_question = self.USER_QUESTIONS[self.language].format(
            attractions=attractions_list_str, them_word=them_word)

        tool_call_hotel, tool_response_hotel = self._tool_exchange(
            "search_hotels", {"pricerange": hotel_pricerange, "area": hotel_area},
            hotels_set_json)

        current_date = self._random_date()
        current_time = self._random_time()
        num_nights = int(self.rng.integers(2, 7))
        checkin_date = current_date + datetime.timedelta(days=1)
        checkout_date = current_date + datetime.timedelta(days=num_nights + 1)

        tool_call_booking, tool_response_booking = self._tool_exchange(
            "book_hotel", {
                "hotel_id": hotel.id,
                "rooms": [{
                    "checkin_date": checkin_date.isoformat(),
                    "checkout_date": checkout_date.isoformat(),
                    "room_type": "double",
                    "num_guests": 2,
                }],
            },
            "Hotel booked successfully")

        hotel_area_adj = self._area_adj(hotel_area)
        if self.language in ("cs", "es", "zh"):
            hotel_pricerange_word = localize_pricerange(hotel_pricerange, self.language, gender="n")
        else:
            hotel_pricerange_word = self._format_pricerange(hotel_pricerange)
        stars_phrase = self._stars_phrase(hotel.stars)

        nights_noun = cs_plural(num_nights, "noc", "noci", "nocí")  # Czech templates only

        placeholders = {
            "tool_call_hotel": tool_call_hotel,
            "tool_response_hotel": tool_response_hotel,
            "tool_call_booking": tool_call_booking,
            "tool_response_booking": tool_response_booking,
        }
        template_vars = {
            "hotel_pricerange": hotel_pricerange_word,
            "hotel_area_adj": hotel_area_adj,
            "hotel_name": capitalize_name(hotel.name),
            "stars_phrase": stars_phrase,
            "hotel_type": localize_hotel_type(hotel.type, self.language),
            "hotel_address": capitalize_name(hotel.address),
            "num_nights": number_to_word(num_nights, language=self.language, gender="f"),
            "nights_noun": nights_noun,
        }
        rendered_messages = self._render_dialogue(dialogue_template, placeholders, template_vars)

        self._append_attraction_queries(selected_attractions, rendered_messages)
        rendered_messages.append({"role": "user", "content": user_question})

        attractions_set_json = json.dumps([a.to_dict() for a in selected_attractions])
        hotel_name = capitalize_name(hotel.name)
        prompt = self.BASELINE_PROMPTS[self.language].format(
            attractions=attractions_list_str,
            hotel_name=hotel_name,
            them_word=them_word,
            units_info=UNITS_INFO[self.language],
            hotels_set_json=hotels_set_json,
            attractions_set_json=attractions_set_json,
        )

        return {
            "prompt_baseline": prompt,
            "messages_dialogue": rendered_messages,
            "target": optimal_order,
            "parameters": {
                "current_date": current_date.isoformat(),
                "current_time": current_time.isoformat("minutes"),
                "hotel_params": {
                    "area": hotel_area,
                    "pricerange": hotel_pricerange,
                },
                "selected_hotel": hotel.to_dict(),
                "selected_attractions": [attr.to_dict() for attr in selected_attractions],
            },
        }

    def _append_attraction_queries(self, selected_attractions: list,
                                   messages: list[dict]) -> None:
        for i, attr in enumerate(selected_attractions):
            attr_name = capitalize_name(attr.name)

            if self.language == "cs":
                if attr.openhours not in ["?", "always", None]:
                    openhours = " " + attr.openhours.capitalize().strip(".") + "."
                elif attr.openhours == "always":
                    openhours = " Otevřeno nonstop."
                else:
                    openhours = ""

                if attr.entrance_fee not in ["?", "free", None]:
                    entrance_fee = " Vstupné je " + format_price(attr.entrance_fee, self.language) + "."
                elif attr.entrance_fee == "free":
                    entrance_fee = " Vstup je zdarma."
                else:
                    entrance_fee = ""
            elif self.language == "es":
                if attr.openhours not in ["?", "always", None]:
                    openhours = " " + attr.openhours.capitalize().strip(".") + "."
                elif attr.openhours == "always":
                    openhours = " Abierto las 24 horas."
                else:
                    openhours = ""

                if attr.entrance_fee not in ["?", "free", None]:
                    entrance_fee = " La entrada cuesta " + format_price(attr.entrance_fee, self.language) + "."
                elif attr.entrance_fee == "free":
                    entrance_fee = " La entrada es gratuita."
                else:
                    entrance_fee = ""
            elif self.language == "zh":
                if attr.openhours not in ["?", "always", None]:
                    openhours = attr.openhours + "。"
                elif attr.openhours == "always":
                    openhours = "全天开放。"
                else:
                    openhours = ""

                if attr.entrance_fee not in ["?", "free", None]:
                    entrance_fee = f"门票{format_price(attr.entrance_fee, self.language)}。"
                elif attr.entrance_fee == "free":
                    entrance_fee = "免费入场。"
                else:
                    entrance_fee = ""
            else:
                if attr.openhours not in ["?", "always", None]:
                    openhours = " " + attr.openhours.capitalize().strip(".") + "."
                elif attr.openhours == "always":
                    openhours = " It is open 24/7."
                else:
                    openhours = ""

                if attr.entrance_fee not in ["?", "free", None]:
                    entrance_fee = " The entrance fee is " + attr.entrance_fee + "."
                elif attr.entrance_fee == "free":
                    entrance_fee = " The entrance is free of charge."
                else:
                    entrance_fee = ""

            if self.language == "cs":
                templates = self.USER_REQUEST_TEMPLATES_FIRST_CS if i == 0 else self.USER_REQUEST_TEMPLATES_ADDITIONAL_CS
            elif self.language == "es":
                templates = self.USER_REQUEST_TEMPLATES_FIRST_ES if i == 0 else self.USER_REQUEST_TEMPLATES_ADDITIONAL_ES
            elif self.language == "zh":
                templates = self.USER_REQUEST_TEMPLATES_FIRST_ZH if i == 0 else self.USER_REQUEST_TEMPLATES_ADDITIONAL_ZH
            else:
                templates = self.USER_REQUEST_TEMPLATES_FIRST if i == 0 else self.USER_REQUEST_TEMPLATES_ADDITIONAL
            user_request = self.rng.choice(templates).format(attr_name=attr_name)

            tool_call, tool_response = self._tool_exchange(
                "search_attractions", {"name": attr.name},
                json.dumps(attr.to_dict()))

            area_adj = self._area_adj(attr.area.value)
            if self.language == "cs":
                assistant_response = f"{attr_name} je {localize_attraction_type(attr.type, self.language)} na adrese {capitalize_name(attr.address)} {area_adj} části města.{openhours}{entrance_fee}"
            elif self.language == "es":
                assistant_response = f"{attr_name} es un {localize_attraction_type(attr.type, self.language)} ubicado en {capitalize_name(attr.address).rstrip(' ,')}, en la zona {area_adj}.{openhours}{entrance_fee}"
            elif self.language == "zh":
                assistant_response = f"{attr_name}是一处位于{capitalize_name(attr.address)}（{area_adj}）的{localize_attraction_type(attr.type, self.language)}。{openhours}{entrance_fee}".rstrip()
            else:
                assistant_response = f"{attr_name} is a {localize_attraction_type(attr.type, self.language)} located at {capitalize_name(attr.address)} in the {area_adj} part of town.{openhours}{entrance_fee}"

            messages.extend([
                {"role": "user", "content": user_request},
                tool_call,
                tool_response,
                {"role": "assistant", "content": assistant_response},
            ])


class HotelPriceGenerator(BenchmarkGenerator):
    USER_MESSAGES = {
        "en": "Can you first calculate the total price for me? {price_body} How much would it cost?",
        "cs": "Můžete mi nejdřív spočítat celkovou cenu? {price_body} Kolik by to stálo?",
        "es": "¿Podría calcularme el precio total? {price_body} ¿Cuánto costaría?",
        "zh": "能帮我算一下总价吗？{price_body}需要多少钱？",
    }

    BASELINE_PROMPTS = {
        "en": "Given the hotel information in JSON format below, calculate the total cost for booking {hotel_name}. {price_body} How much would it cost?\n\nHotels:\n{hotels_matching_json}",
        "cs": "Na základě níže uvedených informací o hotelu ve formátu JSON spočítej celkovou cenu za rezervaci hotelu {hotel_name}. {price_body} Kolik by to stálo?\n\nHotely:\n{hotels_matching_json}",
        "es": "Dada la información del hotel en formato JSON a continuación, calcula el precio total de la reserva de {hotel_name}. {price_body} ¿Cuánto costaría?\n\nHoteles:\n{hotels_matching_json}",
        "zh": "根据以下 JSON 格式的酒店信息，计算预订{hotel_name}的总价。{price_body}需要多少钱？\n\n酒店：\n{hotels_matching_json}",
    }

    def generate(self, dialogue_template: list[dict] | None = None) -> dict:
        hotel_db = self._load_db("hotel_db")

        current_date = self._random_date()
        current_time = self._random_time()

        # Select a random hotel
        hotels = hotel_db.query()
        hotels_with_prices = [h for h in hotels if h.price and (h.price.single or h.price.double or h.price.family)]
        hotel = self.rng.choice(hotels_with_prices, size=1, replace=False)[0]

        num_people = int(self.rng.integers(2, 7))
        num_nights = int(self.rng.integers(2, 8))

        rooms = self._allocate_rooms(num_people, hotel)
        exceptions = self._generate_exceptions(num_people, rooms)
        total_cost = self._calculate_total_cost(rooms, exceptions, num_nights, hotel)

        hotel_params = {
            "area": hotel.area.value,
            "hotel_type": hotel.type,
            "pricerange": hotel.pricerange.value,
        }

        hotels_matching = hotel_db.query(**{k: v for k, v in hotel_params.items() if v is not None})
        hotels_matching_json = json.dumps([h.to_dict() for h in hotels_matching])

        room_counts = Counter(room["type"] for room in rooms)
        room_allocation_str, has_mixed_room_types = self._format_room_allocation(
            rooms, num_people, room_counts)
        exception_str = self._format_exceptions(exceptions, rooms, room_counts)

        # Build query parameters description
        query_parts = []
        if self.language == "cs":
            if hotel_params["pricerange"]:
                query_parts.append(localize_pricerange(hotel_params["pricerange"], self.language, gender="m"))
            if hotel_params["hotel_type"]:
                query_parts.append(localize_hotel_type(hotel_params["hotel_type"], self.language))
            if hotel_params["area"]:
                query_parts.append(f"{self._area_adj(hotel_params['area'])} části města")
            query_desc = " ".join(query_parts) if query_parts else "hotely"
        elif self.language == "zh":
            area_prefix = f"{self._area_adj(hotel_params['area'])}的" if hotel_params["area"] else ""
            pr = localize_pricerange(hotel_params["pricerange"], "zh") if hotel_params["pricerange"] else ""
            ht = localize_hotel_type(hotel_params["hotel_type"], "zh") if hotel_params["hotel_type"] else "酒店"
            query_desc = area_prefix + pr + ht
        elif self.language == "es":
            head = localize_hotel_type(hotel_params["hotel_type"], "es") if hotel_params["hotel_type"] else "alojamiento"
            query_parts.append(f"un {head}")
            if hotel_params["pricerange"]:
                query_parts.append(f"de precio {localize_pricerange(hotel_params['pricerange'], 'es')}")
            if hotel_params["area"]:
                query_parts.append(f"en la zona {self._area_adj(hotel_params['area'])}")
            query_desc = " ".join(query_parts)
        else:
            if hotel_params["pricerange"]:
                query_parts.append(self._format_pricerange(hotel_params["pricerange"]))
            if hotel_params["hotel_type"]:
                query_parts.append(hotel_params['hotel_type'])
            if hotel_params["area"]:
                query_parts.append(f"in the {self._area_adj(hotel_params['area'])} part of town")
            query_desc = " ".join(query_parts) if query_parts else "hotels"

        stars_phrase = self._stars_phrase(hotel.stars)
        if self.language == "cs":
            hotel_formatted = f"{capitalize_name(hotel.name)}, {stars_phrase}{localize_hotel_type(hotel.type, self.language)} se skvělými recenzemi na adrese {capitalize_name(hotel.address)}"
        elif self.language == "zh":
            hotel_formatted = f"{capitalize_name(hotel.name)}，{stars_phrase}{localize_hotel_type(hotel.type, 'zh')}，口碑极好，地址为{capitalize_name(hotel.address)}"
        elif self.language == "es":
            hotel_formatted = f"{capitalize_name(hotel.name)}, un {localize_hotel_type(hotel.type, 'es')}{stars_phrase} con excelentes reseñas en {capitalize_name(hotel.address)}"
        else:
            hotel_formatted = f"{capitalize_name(hotel.name)}, a {stars_phrase}{hotel.type} with great reviews located at {capitalize_name(hotel.address)}"

        nights_word = cs_plural(num_nights, "noc", "noci", "nocí")
        people_word = cs_plural(num_people, "člověka", "lidi", "lidí")

        if has_mixed_room_types:
            room_desc_cap = room_allocation_str[0].upper() + room_allocation_str[1:] if room_allocation_str else ""
            if self.language == "en":
                price_body = f"It's for {number_to_word(num_people)} people staying for {number_to_word(num_nights)} nights. {room_desc_cap}.{exception_str}"
            elif self.language == "cs":
                price_body = f"Je to pro {number_to_word(num_people, self.language)} {people_word} na {number_to_word(num_nights, self.language, gender='f')} {nights_word}. {room_desc_cap}.{exception_str}"
            elif self.language == "zh":
                price_body = f"{number_to_word(num_people, 'zh')}人，住{number_to_word(num_nights, 'zh')}晚。{room_desc_cap}。{exception_str}"
            elif self.language == "es":
                price_body = f"Son {number_to_word(num_people, 'es')} personas para {number_to_word(num_nights, 'es')} noches. {room_desc_cap}.{exception_str}"
        else:
            if self.language == "en":
                price_body = f"It's for {number_to_word(num_people)} people staying for {number_to_word(num_nights)} nights {room_allocation_str}.{exception_str}"
            elif self.language == "cs":
                room_sep = ", " if room_allocation_str.startswith("každý") else " "
                price_body = f"Je to pro {number_to_word(num_people, self.language)} {people_word} na {number_to_word(num_nights, self.language, gender='f')} {nights_word}{room_sep}{room_allocation_str}.{exception_str}"
            elif self.language == "zh":
                price_body = f"{number_to_word(num_people, 'zh')}人，住{number_to_word(num_nights, 'zh')}晚，{room_allocation_str}。{exception_str}"
            elif self.language == "es":
                price_body = f"Son {number_to_word(num_people, 'es')} personas para {number_to_word(num_nights, 'es')} noches {room_allocation_str}.{exception_str}"

        user_message = self.USER_MESSAGES[self.language].format(
            price_body=price_body)

        tool_call_hotel, tool_response_hotel = self._tool_exchange(
            "search_hotels", {k: v for k, v in hotel_params.items() if v is not None},
            hotels_matching_json)

        placeholders = {
            "tool_call_hotel": tool_call_hotel,
            "tool_response_hotel": tool_response_hotel,
        }
        template_vars = {
            "query_desc": query_desc,
            "hotel_formatted": hotel_formatted,
            "user_message": user_message,
        }
        rendered_messages = self._render_dialogue(dialogue_template, placeholders, template_vars)

        hotel_name = capitalize_name(hotel.name)
        prompt = self.BASELINE_PROMPTS[self.language].format(
            hotel_name=hotel_name, price_body=price_body, hotels_matching_json=hotels_matching_json)

        return {
            "prompt_baseline": prompt,
            "messages_dialogue": rendered_messages,
            "target": total_cost,
            "parameters": {
                "current_date": current_date.isoformat(),
                "current_time": current_time.isoformat("minutes"),
                "hotel_params": hotel_params,
                "selected_hotel": hotel.to_dict(),
                "all_hotels": [h.to_dict() for h in hotels_matching],
                "booking_params": {
                    "num_people": num_people,
                    "num_nights": num_nights,
                    "rooms": rooms,
                    "exceptions": exceptions,
                },
            },
        }

    def _allocate_rooms(self, num_people: int, hotel) -> list[dict]:
        remaining_people = num_people
        rooms: list[dict] = []

        available_room_types: list[tuple[str, int]] = []
        if hotel.price.family is not None:
            available_room_types.append(("family", 4))
        if hotel.price.double is not None:
            available_room_types.append(("double", 2))
        if hotel.price.single is not None:
            available_room_types.append(("single", 1))

        while remaining_people > 0:
            valid_room_types = [(room_type, capacity) for room_type, capacity in available_room_types
                               if capacity <= remaining_people]

            if not valid_room_types:
                if available_room_types:
                    rooms.append({"type": available_room_types[0][0], "people": remaining_people})
                break

            selected_idx = int(self.rng.integers(0, len(valid_room_types)))
            room_type, capacity = valid_room_types[selected_idx]
            rooms.append({"type": room_type, "people": capacity})
            remaining_people -= capacity

        return rooms

    def _generate_exceptions(self, num_people: int, rooms: list[dict]) -> list[dict]:
        max_exceptions = max(1, num_people // 2 - 1) if num_people > 2 else 0
        num_exceptions = int(self.rng.integers(0, max_exceptions + 1)) if max_exceptions > 0 else 0

        if num_exceptions == 0:
            return []

        exception_types = [
            ("check-out", ["check out one day earlier", "check out one day later"]),
            ("check-in", ["check in one day earlier", "check in one day later"]),
        ]

        exceptions = []
        exception_people = self.rng.choice(num_people, size=num_exceptions, replace=False)

        people_by_room = self._people_by_room(rooms)
        for person_idx in exception_people:
            room_idx = next((i for i, people in enumerate(people_by_room) if person_idx in people), 0)

            exception_type_idx = int(self.rng.integers(0, len(exception_types)))
            exception_category, exception_phrases = exception_types[exception_type_idx]
            exception_phrase_idx = int(self.rng.integers(0, len(exception_phrases)))
            exception_phrase = exception_phrases[exception_phrase_idx]

            if "earlier" in exception_phrase:
                nights_change = -1 if exception_category == "check-out" else 1
            else:
                nights_change = 1 if exception_category == "check-out" else -1

            exceptions.append({
                "person_idx": int(person_idx),
                "room_idx": room_idx,
                "category": exception_category,
                "phrase": exception_phrase,
                "nights_change": nights_change,
            })

        return exceptions

    def _calculate_total_cost(self, rooms: list[dict], exceptions: list[dict],
                              num_nights: int, hotel) -> float:
        total_cost = 0.0
        for room, people_in_room in zip(rooms, self._people_by_room(rooms)):
            person_schedules = {
                pid: {"checkin": 0, "checkout": num_nights}
                for pid in people_in_room
            }

            for exception in exceptions:
                if exception["person_idx"] in people_in_room:
                    if exception["category"] == "check-in":
                        person_schedules[exception["person_idx"]]["checkin"] -= exception["nights_change"]
                    else:
                        person_schedules[exception["person_idx"]]["checkout"] += exception["nights_change"]

            earliest_checkin = min(s["checkin"] for s in person_schedules.values())
            latest_checkout = max(s["checkout"] for s in person_schedules.values())
            room_price = float(getattr(hotel.price, room["type"]))
            total_cost += room_price * (latest_checkout - earliest_checkin)

        return total_cost

    @staticmethod
    def _people_by_room(rooms: list[dict]) -> list[range]:
        """The indices of the people in each room (people are numbered room by room)."""
        people_by_room, start = [], 0
        for room in rooms:
            people_by_room.append(range(start, start + room["people"]))
            start += room["people"]
        return people_by_room

    # Room-type names in Chinese, and in Spanish (singular / plural).
    ZH_ROOMS = {"single": "单人间", "double": "双人间", "family": "家庭房"}
    ES_ROOMS_SG = {"single": "habitación individual", "double": "habitación doble", "family": "habitación familiar"}
    ES_ROOMS_PL = {"single": "habitaciones individuales", "double": "habitaciones dobles", "family": "habitaciones familiares"}

    # Czech hard-adjective stems for room types (+ ý/ém/é/ých for the case).
    CS_ROOM_STEM = {"single": "jednolůžkov", "double": "dvoulůžkov", "family": "rodinn"}

    # Locative forms of small numerals, with the matching "v"/"ve" preposition.
    CS_NUM_LOC = {2: ("ve", "dvou"), 3: ("ve", "třech"), 4: ("ve", "čtyřech"),
                  5: ("v", "pěti"), 6: ("v", "šesti")}

    def _room_adj_cs(self, room_type: str, case: str) -> str:
        return self.CS_ROOM_STEM[room_type] + {"nom": "ý", "loc": "ém", "pl": "é", "locpl": "ých"}[case]

    def _room_loc_cs(self, room_type: str, plural: bool = False) -> str:
        prep = "ve" if room_type == "double" else "v"
        if plural:
            return f"{prep} {self._room_adj_cs(room_type, 'locpl')} pokojích"
        return f"{prep} {self._room_adj_cs(room_type, 'loc')} pokoji"

    @staticmethod
    def _people_cs(n: int) -> str:
        if n == 1:
            return "jedna osoba"
        return f"{number_to_word(n, 'cs')} {cs_plural(n, 'člověk', 'lidi', 'lidí')}"

    @staticmethod
    def _will_cs(n: int) -> str:
        return "budou" if n in [2, 3, 4] else "bude"

    @staticmethod
    def _room_groups(rooms: list[dict], room_counts: Counter):
        """For describing a mixed allocation: one tuple per room type, fewest rooms
        (then fewest people) first: (room_type, number of rooms, people in them,
        people in the first such room, use_others). `use_others` marks the second
        of exactly two groups, which the descriptions call "the others"."""
        people_by_type: dict[str, int] = defaultdict(int)
        for room in rooms:
            people_by_type[room["type"]] += room["people"]
        room_types = sorted(room_counts, key=lambda rt: (room_counts[rt], people_by_type[rt]))
        for idx, room_type in enumerate(room_types):
            first_room_people = next(r["people"] for r in rooms if r["type"] == room_type)
            use_others = idx == len(room_types) - 1 and len(room_types) == 2
            yield room_type, room_counts[room_type], people_by_type[room_type], first_room_people, use_others

    def _format_room_allocation_cs(self, rooms: list[dict], num_people: int,
                                   room_counts: Counter) -> tuple[str, bool]:
        if room_counts == Counter(single=num_people):
            return "každý ve vlastním jednolůžkovém pokoji", False

        if len(room_counts) > 1:
            room_parts = []
            for room_type, count, total_people, people_count, use_others in self._room_groups(rooms, room_counts):
                if count == 1 and room_type in ["family", "double"] and people_count > 1:
                    if use_others:
                        room_parts.append(f"ostatní budou sdílet {self._room_adj_cs(room_type, 'nom')} pokoj")
                    else:
                        room_parts.append(f"{self._people_cs(people_count)} {self._will_cs(people_count)} sdílet {self._room_adj_cs(room_type, 'nom')} pokoj")
                elif count > 1 and room_type in ["family", "double"]:
                    if use_others:
                        room_parts.append(f"ostatní budou sdílet {self._room_adj_cs(room_type, 'pl')} pokoje")
                    else:
                        room_parts.append(f"{self._people_cs(total_people)} {self._will_cs(total_people)} sdílet {self._room_adj_cs(room_type, 'pl')} pokoje")
                else:
                    if count == 1:
                        if people_count == 1:
                            if use_others:
                                room_parts.append(f"další bude {self._room_loc_cs(room_type)}")
                            else:
                                room_parts.append(f"jedna osoba bude {self._room_loc_cs(room_type)}")
                        else:
                            if use_others:
                                room_parts.append(f"ostatní budou {self._room_loc_cs(room_type)}")
                            else:
                                room_parts.append(f"{self._people_cs(people_count)} {self._will_cs(people_count)} {self._room_loc_cs(room_type)}")
                    else:
                        if room_type == "single" and total_people >= 2:
                            if use_others:
                                room_parts.append("ostatní budou mít každý vlastní jednolůžkový pokoj")
                            else:
                                room_parts.append(f"{self._people_cs(total_people)} {self._will_cs(total_people)} mít každý vlastní jednolůžkový pokoj")
                        else:
                            if use_others:
                                room_parts.append(f"ostatní budou {self._room_loc_cs(room_type, plural=True)}")
                            else:
                                room_parts.append(f"{self._people_cs(total_people)} {self._will_cs(total_people)} {self._room_loc_cs(room_type, plural=True)}")

            return " a ".join(room_parts), True

        room_parts = []
        for room_type, count in room_counts.items():
            if count == 1:
                room_parts.append(self._room_loc_cs(room_type))
            else:
                prep, num_loc = self.CS_NUM_LOC.get(count, ("v", number_to_word(count, "cs")))
                room_parts.append(f"{prep} {num_loc} {self._room_adj_cs(room_type, 'locpl')} pokojích")
        return " a ".join(room_parts), False

    def _format_room_allocation_zh(self, rooms: list[dict], num_people: int,
                                   room_counts: Counter) -> tuple[str, bool]:
        if room_counts == Counter(single=num_people):
            return "每人各住一间单人间", False

        if len(room_counts) > 1:
            room_parts = []
            for room_type, count, total_people, _, _ in self._room_groups(rooms, room_counts):
                if room_type == "single" and count > 1:
                    room_parts.append(f"{number_to_word(total_people, 'zh')}人各住一间单人间")
                elif count == 1:
                    if total_people == 1:
                        room_parts.append(f"{number_to_word(1, 'zh')}人住一间{self.ZH_ROOMS[room_type]}")
                    else:
                        room_parts.append(f"{number_to_word(total_people, 'zh')}人共住一间{self.ZH_ROOMS[room_type]}")
                else:
                    room_parts.append(f"{number_to_word(total_people, 'zh')}人共住{number_to_word(count, 'zh')}间{self.ZH_ROOMS[room_type]}")
            return "，".join(room_parts), True

        room_parts = []
        for room_type, count in room_counts.items():
            room_parts.append(f"{number_to_word(count, 'zh')}间{self.ZH_ROOMS[room_type]}")
        return "，".join(room_parts), False

    def _format_room_allocation_es(self, rooms: list[dict], num_people: int,
                                   room_counts: Counter) -> tuple[str, bool]:
        if room_counts == Counter(single=num_people):
            return "cada uno en su propia habitación individual", False

        if len(room_counts) > 1:
            room_parts = []
            for room_type, count, total_people, people_count, use_others in self._room_groups(rooms, room_counts):
                if count == 1 and room_type in ["family", "double"] and people_count > 1:
                    if use_others:
                        room_parts.append(f"los demás compartirán una {self.ES_ROOMS_SG[room_type]}")
                    else:
                        room_parts.append(f"{number_to_word(people_count, 'es')} personas compartirán una {self.ES_ROOMS_SG[room_type]}")
                elif count > 1 and room_type in ["family", "double"]:
                    if use_others:
                        room_parts.append(f"los demás compartirán {self.ES_ROOMS_PL[room_type]}")
                    else:
                        room_parts.append(f"{number_to_word(total_people, 'es')} personas compartirán {self.ES_ROOMS_PL[room_type]}")
                elif count == 1:
                    if people_count == 1:
                        if use_others:
                            room_parts.append(f"el otro estará en una {self.ES_ROOMS_SG[room_type]}")
                        else:
                            room_parts.append(f"una persona estará en una {self.ES_ROOMS_SG[room_type]}")
                    else:
                        if use_others:
                            room_parts.append(f"los demás estarán en una {self.ES_ROOMS_SG[room_type]}")
                        else:
                            room_parts.append(f"{number_to_word(people_count, 'es')} personas estarán en una {self.ES_ROOMS_SG[room_type]}")
                else:
                    if room_type == "single":
                        if use_others:
                            room_parts.append("los demás tendrán habitaciones individuales")
                        else:
                            room_parts.append(f"{number_to_word(total_people, 'es')} personas tendrán habitaciones individuales")
                    else:
                        if use_others:
                            room_parts.append(f"los demás estarán en {self.ES_ROOMS_PL[room_type]}")
                        else:
                            room_parts.append(f"{number_to_word(total_people, 'es')} personas estarán en {self.ES_ROOMS_PL[room_type]}")

            return " y ".join(room_parts), True

        room_parts = []
        for room_type, count in room_counts.items():
            if count == 1:
                room_parts.append(f"una {self.ES_ROOMS_SG[room_type]}")
            else:
                room_parts.append(f"{number_to_word(count, 'es')} {self.ES_ROOMS_PL[room_type]}")
        return f"en {join_list(room_parts, 'es')}", False

    def _format_room_allocation_en(self, rooms: list[dict], num_people: int,
                                   room_counts: Counter) -> tuple[str, bool]:
        if room_counts == Counter(single=num_people):
            return "each in their own single room", False

        if len(room_counts) > 1:
            room_parts = []
            for room_type, count, total_people, people_count, use_others in self._room_groups(rooms, room_counts):
                if count == 1 and room_type in ["family", "double"] and people_count > 1:
                    if use_others:
                        room_parts.append(f"the others will share a {room_type} room")
                    else:
                        room_parts.append(f"{number_to_word(people_count)} people will share a {room_type} room")
                elif count > 1 and room_type in ["family", "double"]:
                    if use_others:
                        room_parts.append(f"the others will share {room_type} rooms")
                    else:
                        room_parts.append(f"{number_to_word(total_people)} people will share {room_type} rooms")
                else:
                    if count == 1:
                        if people_count == 1:
                            if use_others:
                                room_parts.append(f"the other will stay in a {room_type} room")
                            else:
                                room_parts.append(f"one person will stay in a {room_type} room")
                        else:
                            if use_others:
                                room_parts.append(f"the others will stay in a {room_type} room")
                            else:
                                room_parts.append(f"{number_to_word(people_count)} people will stay in a {room_type} room")
                    else:
                        if room_type == "single" and total_people >= 2:
                            if use_others:
                                room_parts.append(f"the others will each stay in their own single room")
                            else:
                                room_parts.append(f"{number_to_word(total_people)} people will each stay in their own single room")
                        else:
                            if use_others:
                                room_parts.append(f"the others will stay in {room_type} rooms")
                            else:
                                room_parts.append(f"{number_to_word(total_people)} people will stay in {room_type} rooms")

            return " and ".join(room_parts), True

        room_parts = []
        for room_type, count in room_counts.items():
            if count == 1:
                room_parts.append(f"a {room_type} room")
            else:
                room_parts.append(f"{number_to_word(count)} {room_type} rooms")

        return f"in {join_list(room_parts, 'en')}", False

    def _format_room_allocation(self, rooms: list[dict], num_people: int,
                                room_counts: Counter) -> tuple[str, bool]:
        """(How the people are split into rooms, whether there are several room types.)"""
        format_for_language = {
            "en": self._format_room_allocation_en,
            "cs": self._format_room_allocation_cs,
            "es": self._format_room_allocation_es,
            "zh": self._format_room_allocation_zh,
        }[self.language]
        return format_for_language(rooms, num_people, room_counts)

    def _format_exceptions(self, exceptions: list[dict], rooms: list[dict],
                           room_counts: Counter) -> str:
        if not exceptions:
            return ""

        exception_groups: Counter[tuple[str, str | None]] = Counter()
        exception_rooms: dict[tuple[str, str | None], set[int]] = defaultdict(set)
        for exception in exceptions:
            if len(room_counts) == 1:
                key = (exception['phrase'], None)
            else:
                room_type = rooms[exception["room_idx"]]["type"]
                key = (exception['phrase'], room_type)
            exception_groups[key] += 1
            exception_rooms[key].add(exception["room_idx"])

        cs_phrases = {
            "check out one day earlier": "se odhlásí o den dříve",
            "check out one day later": "se odhlásí o den později",
            "check in one day earlier": "se ubytuje o den dříve",
            "check in one day later": "se ubytuje o den později",
        }
        zh_phrases = {
            "check out one day earlier": "提前一天退房",
            "check out one day later": "推迟一天退房",
            "check in one day earlier": "提前一天入住",
            "check in one day later": "推迟一天入住",
        }
        es_phrases = {
            "check out one day earlier": ("saldrá", "saldrán", "un día antes"),
            "check out one day later": ("saldrá", "saldrán", "un día después"),
            "check in one day earlier": ("llegará", "llegarán", "un día antes"),
            "check in one day later": ("llegará", "llegarán", "un día después"),
        }

        exception_parts = []
        for (phrase, room_type), count in exception_groups.items():
            multiple_rooms = len(exception_rooms[(phrase, room_type)]) > 1
            if self.language == "cs":
                person_str = self._people_cs(count)
                phrase_cs = cs_phrases.get(phrase, phrase)
                if room_type is None:
                    exception_parts.append(f"{person_str} {phrase_cs}")
                else:
                    room_loc = self._room_loc_cs(room_type, plural=multiple_rooms)
                    exception_parts.append(f"{person_str} {room_loc} {phrase_cs}")
            elif self.language == "zh":
                phrase_zh = zh_phrases.get(phrase, phrase)
                count_zh = number_to_word(count, "zh")
                if room_type is None:
                    exception_parts.append(f"{count_zh}人{phrase_zh}")
                else:
                    exception_parts.append(f"{count_zh}人（{self.ZH_ROOMS[room_type]}）{phrase_zh}")
            elif self.language == "es":
                singular_verb, plural_verb, tail = es_phrases[phrase]
                verb = singular_verb if count == 1 else plural_verb
                person_str = "una persona" if count == 1 else f"{number_to_word(count, 'es')} personas"
                if room_type is None:
                    exception_parts.append(f"{person_str} {verb} {tail}")
                else:
                    room_str = self.ES_ROOMS_PL[room_type] if multiple_rooms else self.ES_ROOMS_SG[room_type]
                    exception_parts.append(f"{person_str} en {room_str} {verb} {tail}")
            else:
                person_str = "one person" if count == 1 else f"{number_to_word(count)} people"
                if room_type is None:
                    exception_parts.append(f"{person_str} will {phrase}")
                else:
                    room_str = f"{room_type} rooms" if multiple_rooms else f"a {room_type} room"
                    exception_parts.append(f"{person_str} in {room_str} will {phrase}")

        if self.language == "zh":
            return "，".join(exception_parts) + "。"
        if self.language == "en":
            and_conjunction = "and"
        elif self.language == "cs":
            and_conjunction = "a"
        else:
            and_conjunction = "y"

        if len(exception_parts) == 1:
            return " " + exception_parts[0].capitalize() + "."
        elif len(exception_parts) == 2:
            return " " + exception_parts[0].capitalize() + " " + and_conjunction + " " + exception_parts[1] + "."
        else:
            return (
                " " +
                exception_parts[0].capitalize() +
                ", " +
                ", ".join(exception_parts[1:-1]) +
                ", " +
                and_conjunction +
                " " +
                exception_parts[-1] +
                "."
            )


def is_direction_correct(asked_direction: str, location1: tuple, location2: tuple) -> bool:
    dx = location2[0] - location1[0]
    dy = location2[1] - location1[1]

    if asked_direction == 'north':
        return dy > 0
    elif asked_direction == 'south':
        return dy < 0
    elif asked_direction == 'east':
        return dx > 0
    elif asked_direction == 'west':
        return dx < 0
    else:
        raise ValueError(f"Invalid direction: {asked_direction}")


def capitalize_name(name: str) -> str:
    return ' '.join([word.capitalize() for word in name.split()])


def distance_meters(location1: tuple, location2: tuple) -> float:
    return math.sqrt((location1[0] - location2[0])**2 + (location1[1] - location2[1])**2)
