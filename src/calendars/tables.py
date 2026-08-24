"""Static Spanish holiday tables: national, regional, province mapping.

Spain is three-tier -- national (~9/yr), regional (~4/yr per autonomous
community), local (2/yr per municipality). The tiers do NOT overlap, so a
Barcelona restaurant sees a different calendar from a Sevilla one."""

import numpy as np
import pandas as pd

NATIONAL_FIXED = [
    (1, 1, "ano_nuevo"),
    (1, 6, "reyes"),                 # Epiphany -- huge family meal day
    (5, 1, "dia_trabajo"),
    (8, 15, "asuncion"),
    (10, 12, "fiesta_nacional"),
    (11, 1, "todos_santos"),
    (12, 6, "constitucion"),
    (12, 8, "inmaculada"),
    (12, 25, "navidad"),
]

# Regional holidays by autonomous-community ISO code. Not exhaustive -- these
# are the ones with the largest measured demand impact. Extend per deployment.
REGIONAL_FIXED = {
    "AN": [(2, 28, "dia_andalucia")],
    "AR": [(4, 23, "dia_aragon")],
    "AS": [(9, 8, "dia_asturias")],
    "CB": [(7, 28, "dia_cantabria")],
    "CL": [(4, 23, "dia_castilla_leon")],
    "CM": [(5, 31, "dia_castilla_mancha")],
    "CN": [(5, 30, "dia_canarias")],
    "CT": [(9, 11, "diada"), (4, 23, "sant_jordi"), (6, 24, "sant_joan")],
    "EX": [(9, 8, "dia_extremadura")],
    "GA": [(7, 25, "dia_galicia")],
    "IB": [(3, 1, "dia_baleares")],
    "MC": [(6, 9, "dia_murcia")],
    "MD": [(5, 2, "dos_mayo"), (5, 15, "san_isidro")],
    "NC": [(12, 3, "san_francisco_javier")],
    "PV": [(10, 25, "euskadi")],
    "RI": [(6, 9, "dia_rioja")],
    "VC": [(10, 9, "dia_valencia"), (3, 19, "san_jose")],
}

# Cultural high-demand days that are NOT public holidays but drive restaurant
# bookings hard. These matter more to a restaurant than several real holidays.
CULTURAL = [
    (2, 14, "san_valentin"),      # couples dining -- major booking night
    (5, 1, "dia_madre_approx"),   # first Sunday of May, resolved below
    (12, 24, "nochebuena"),       # Christmas Eve -- huge, then Dec 25 collapses
    (12, 31, "nochevieja"),       # New Year's Eve -- peak night of the year
]


# Province -> autonomous-community code. Used to resolve the regional tier
# when the scraper is unavailable and only the computed calendar is possible.
# Province names match the `holidays-es` Province enum values.
PROVINCE_TO_REGION = {
    "alava": "PV", "albacete": "CM", "alicante": "VC", "almeria": "AN",
    "asturias": "AS", "avila": "CL", "badajoz": "EX", "baleares": "IB",
    "barcelona": "CT", "bilbao": "PV", "burgos": "CL", "caceres": "EX",
    "cadiz": "AN", "cantabria": "CB", "castellon": "VC", "ceuta": "CE",
    "ciudad-real": "CM", "cordoba": "AN", "la-coruna": "GA", "cuenca": "CM",
    "gijon": "AS", "girona": "CT", "granada": "AN", "guadalajara": "CM",
    "guipuzcoa": "PV", "huelva": "AN", "huesca": "AR", "jaen": "AN",
    "leon": "CL", "lleida": "CT", "lugo": "GA", "madrid": "MD",
    "malaga": "AN", "melilla": "ML", "murcia": "MC", "navarra": "NC",
    "ourense": "GA", "palencia": "CL", "las-palmas": "CN", "pontevedra": "GA",
    "la-rioja": "RI", "salamanca": "CL", "san-sebastian": "PV",
    "santa-cruz-de-tenerife": "CN", "segovia": "CL", "sevilla": "AN",
    "soria": "CL", "tarragona": "CT", "teruel": "AR", "toledo": "CM",
    "valencia": "VC", "valladolid": "CL", "vizcaya": "PV", "zamora": "CL",
    "zaragoza": "AR",
}
