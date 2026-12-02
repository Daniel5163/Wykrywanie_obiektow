
import unicodedata


# Polskie nazwy przedmiotów i odpowiadające im klasy YOLO
OBJECTS = {
    "jablko": ("apple", "jabłko"),
    "banan": ("banana", "banana"),
    "pomarancza": ("orange", "pomarańczę"),
    "telefon": ("cell phone", "telefon"),
    "komorka": ("cell phone", "telefon"),
    "laptop": ("laptop", "laptop"),
    "komputer": ("laptop", "laptop"),
    "mysz": ("mouse", "mysz"),
    "klawiatura": ("keyboard", "klawiaturę"),
    "butelka": ("bottle", "butelkę"),
    "kubek": ("cup", "kubek"),
    "ksiazka": ("book", "książkę"),
    "krzeslo": ("chair", "krzesło"),
    "kanapa": ("couch", "kanapę"),
    "stol": ("dining table", "stół"),
    "telewizor": ("tv", "telewizor"),
    "zegar": ("clock", "zegar"),
    "nozyczki": ("scissors", "nożyczki"),
    "plecak": ("backpack", "plecak"),
    "samochod": ("car", "samochód"),
    "rower": ("bicycle", "rower"),
    "autobus": ("bus", "autobus"),
    "motocykl": ("motorcycle", "motocykl"),
    "pies": ("dog", "psa"),
    "kot": ("cat", "kota"),
    "ptak": ("bird", "ptaka"),
    "kon": ("horse", "konia"),
    "krowa": ("cow", "krowę"),
    "but": ("shoe", "but"),
    "pizza": ("pizza", "pizzę"),
    "kanapka": ("sandwich", "kanapkę"),
    "marchewka": ("carrot", "marchewkę"),
    "brokul": ("broccoli", "brokuł"),
    "miska": ("bowl", "miskę"),
    "lyzka": ("spoon", "łyżkę"),
    "widelec": ("fork", "widelec"),
    "noz": ("knife", "nóż"),
    "walizka": ("suitcase", "walizkę"),
    "parasol": ("umbrella", "parasol"),
    "pilka": ("sports ball", "piłkę"),
    "lodka": ("boat", "łódkę"),
}


def normalize(text):

    text = text.lower()

    text = unicodedata.normalize("NFD", text)

    text = "".join(
        char for char in text
        if unicodedata.category(char) != "Mn"
    )

    return text.strip()


def recognize_command(text):

    text = normalize(text)

    # Potwierdzenie zamknięcia
    if any(phrase in text for phrase in [
        "potwierdzam",
        "tak potwierdzam",
        "tak zakoncz",
        "tak zamknij"
    ]):
        return {
            "action": "confirm_exit"
        }

    # Anulowanie zamknięcia
    if any(phrase in text for phrase in [
        "nie",
        "anuluj",
        "zostan",
        "nie zamykaj"
    ]):
        return {
            "action": "cancel_exit"
        }

    # Rozpoczęcie zamykania
    if any(phrase in text for phrase in [
        "zakoncz",
        "wylacz asystenta",
        "zamknij program"
    ]):
        return {
            "action": "exit"
        }

    # Zatrzymanie wyszukiwania
    if any(phrase in text for phrase in [
        "przestan szukac",
        "anuluj wyszukiwanie"
    ]):
        return {
            "action": "all"
        }

    # Pokazanie wszystkich obiektów
    if any(phrase in text for phrase in [
        "co widzisz",
        "jakie przedmioty widzisz",
        "pokaz przedmioty",
        "pokaz wszystko",
        "pokaz wszystkie przedmioty"
    ]):
        return {
            "action": "all"
        }

    # Wyszukiwanie konkretnego obiektu
    for alias in sorted(OBJECTS, key=len, reverse=True):

        if alias in text:

            class_name, display_name = OBJECTS[alias]

            return {
                "action": "search",
                "class": class_name,
                "name": display_name
            }

    return None
