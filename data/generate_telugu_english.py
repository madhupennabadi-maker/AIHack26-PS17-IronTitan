"""Generate simulated citizen grievances for Kurnool district (English, te-en code-mixed, Telugu).

Creates ~3,000 realistic, noisy complaints across 8 departments (3-5 sub-categories each),
with ~10% near-duplicate complaints (same issue, same area, close timestamps) and synthetic PII
so downstream PII masking can be tested end-to-end.
"""

from __future__ import annotations

import argparse
import os
import random
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

RANDOM_SEED = 42

KURNOOL_AREAS: List[str] = [
    "Kurnool Urban",
    "Adoni",
    "Nandyal",
    "Yemmiganur",
    "Dhone",
    "Nandikotkur",
    "Allagadda",
    "Atmakur",
    "Alur",
    "Kodumur",
    "Pattikonda",
    "Mantralayam",
    "Gudur",
    "Bethamcherla",
    "Banaganapalle",
    "Kallur",
]

LOCALITIES: List[str] = [
    "Main Bazar",
    "Teachers Colony",
    "RTC Colony",
    "Gandhi Nagar",
    "Old Town",
    "Ward 4",
    "Ward 7",
    "Ward 12",
    "Ward 18",
    "Near Bus Stand",
    "Station Road",
    "Temple Street",
]

FIRST_NAMES: List[str] = [
    "Ramesh", "Suresh", "Lakshmi", "Venkatesh", "Anitha", "Kiran", "Padma",
    "Srinivas", "Prasad", "Kavitha", "Nagesh", "Swathi", "Mahesh", "Divya",
    "Harish", "Sailaja", "Rajesh", "Bhavani", "Naresh", "Deepika",
]

LAST_NAMES: List[str] = [
    "Reddy", "Naidu", "Rao", "Sharma", "Goud", "Kumar", "Devi", "Babu",
    "Setty", "Varma", "Shetty", "Begum", "Khan", "Yadav",
]

EMOJIS: List[str] = ["😡", "🙏", "⚠️", "🚨", "😞", "❗", "🆘"]

# Department -> {sub_category: (base_urgency, templates_by_lang)}
# Templates use {area}, {loc}, {days}
TAXONOMY: Dict[str, Dict[str, Tuple[int, Dict[str, List[str]]]]] = {
    "Water Supply": {
        "No Water Supply": (
            74,
            {
                "en": [
                    "No drinking water supply in {loc}, {area} for the past {days} days. Families are struggling.",
                    "Municipal tap water completely stopped in {area} {loc} since {days} days pls send tanker.",
                    "Water supply cut off without notice at {loc} ({area}). Urgent drinking water needed.",
                    "Dry taps in {area} {loc} for {days} days, elders and kids facing severe issue.",
                ],
                "te-en": [
                    "Maa street {loc} lo water supply ledu {days} days nunchi, chala ibbandi ga undi.",
                    "{area} {loc} lo nallalu ravatam ledu {days} rojula nunchi, urgent ga water ivvandi.",
                    "Drinking water assalu ledu {loc} {area} lo, {days} days ayindi tanker pampandi pls.",
                    "{loc} lo tap water stop ayindi {days} days nundi, pillalu musali vallu ibbandi padutunnaru.",
                ],
                "te": [
                    "{area} {loc} లో {days} రోజుల నుండి మంచినీటి సరఫరా లేదు. దయచేసి త్వరగా ట్యాంకర్ పంపండి.",
                    "మా వీధి {loc} లో నల్లా నీళ్లు రావడం లేదు, చాలా ఇబ్బందిగా ఉంది.",
                    "{area} ప్రాంతంలో {days} రోజులుగా తాగునీరు రావడం లేదు, వెంటనే స్పందించండి.",
                ],
            },
        ),
        "Contaminated Water": (
            86,
            {
                "en": [
                    "Dirty muddy water coming from taps in {loc}, {area}. Foul smell and unsafe for drinking.",
                    "Sewage mixed with drinking water pipeline at {area} {loc}. People falling sick.",
                    "Yellowish bad smelling tap water supplied in {loc}, {area} for {days} days.",
                    "Contaminated water supply in {area} {loc}, children getting stomach infection.",
                ],
                "te-en": [
                    "{loc} {area} lo muriki neellu vastunnayi tap lo, bad smell vastundi tagadaniki ledu.",
                    "Drinking water lo drainage mix avutundi {area} {loc} lo, health kharab avutundi.",
                    "Maa {loc} lo pachaga chedu vasana neellu ostunnayi {days} days nunchi.",
                    "{area} {loc} tap water lo purugulu dirty water vastundi urgent ga check cheyandi.",
                ],
                "te": [
                    "{area} {loc} లో నల్లాల్లో మురికి నీరు వస్తోంది, దుర్వాసనతో తాగడానికి వీలులేదు.",
                    "తాగునీటి పైపులో డ్రైనేజీ నీరు కలుస్తోంది, {loc} లో జనం అనారోగ్యం పాలవుతున్నారు.",
                    "{area} లో కలుషిత నీరు సరఫరా అవుతోంది, వెంటనే శుభ్రమైన నీరు ఇవ్వండి.",
                ],
            },
        ),
        "Pipeline Leakage": (
            62,
            {
                "en": [
                    "Main water pipeline burst near {loc}, {area}. Thousands of litres wasting on road.",
                    "Continuous water leakage from broken valve at {area} {loc} since {days} days.",
                    "Underground drinking water pipe leaking heavily in {loc}, {area}.",
                    "Water pipe damaged near {loc} {area}, street flooded with clean water.",
                ],
                "te-en": [
                    "{area} {loc} daggara main water pipe pagilindi, neellu anta road meeda pothunnayi.",
                    "{loc} lo water pipeline leakage {days} days nunchi undi, evaru repair cheyadam ledu.",
                    "Drinking water pipe burst ayindi {area} {loc} lo, chala water waste avutundi.",
                    "{loc} corner lo pipe leak ayi road anta water nilichindi.",
                ],
                "te": [
                    "{area} {loc} వద్ద ప్రధాన నీటి పైపులైన్ పగిలి నీరు వృథా అవుతోంది.",
                    "{loc} లో నీటి పైపు లీకేజీ వల్ల రోడ్డుపై నీరు నిలుస్తోంది, త్వరగా మరమ్మతు చేయండి.",
                ],
            },
        ),
        "Low Water Pressure": (
            50,
            {
                "en": [
                    "Very low water pressure in {loc}, {area}. Water barely reaches ground floor taps.",
                    "Tap water pressure too weak in {area} {loc} for {days} days, cannot fill two pots.",
                    "Low pressure in municipal water line at {loc}, {area} during morning hours.",
                ],
                "te-en": [
                    "{loc} {area} lo water pressure chala takkuva vastundi, oka bindhe kuda nindadam ledu.",
                    "Morning time lo {area} {loc} lo neellu chala slow ga ostunnayi {days} days nunchi.",
                    "Water pressure ledu {loc} lo, motors kuda ekkadam ledu.",
                ],
                "te": [
                    "{area} {loc} లో నీటి ప్రెషర్ చాలా తక్కువగా ఉంది, బిందెలు నిండడం లేదు.",
                    "మా కాలనీ {loc} లో నల్లా నీళ్లు చాలా నెమ్మదిగా వస్తున్నాయి.",
                ],
            },
        ),
    },
    "Electricity": {
        "Power Outage": (
            68,
            {
                "en": [
                    "Frequent power cuts in {loc}, {area} for {days} days. No electricity since last night.",
                    "Unscheduled power outage at {area} {loc} for over 8 hours in peak heat.",
                    "Complete blackout in {loc}, {area}. Students and patients suffering without current.",
                    "Power keeps tripping every hour in {area} {loc} since {days} days.",
                ],
                "te-en": [
                    "{area} {loc} lo current ledu night nunchi, chala ukkapotha ga undi.",
                    "Daily 6 hours power cut chestunnaru {loc} {area} lo {days} days nunchi.",
                    "Current frequent ga pothundi {loc} lo, patients ki elders ki chala kastam.",
                    "{area} {loc} lo power outage ayindi, helpline call chesthe lift cheyadam ledu.",
                ],
                "te": [
                    "{area} {loc} లో రాత్రి నుండి కరెంట్ లేదు, ప్రజలు తీవ్ర ఇబ్బంది పడుతున్నారు.",
                    "మా వీధి {loc} లో రోజుకు చాలా సార్లు విద్యుత్ కోతలు విధిస్తున్నారు.",
                ],
            },
        ),
        "Sparking / Loose Wires": (
            93,
            {
                "en": [
                    "Electric pole wires sparking dangerously near {loc}, {area}. Risk of fire and electrocution.",
                    "Live electric cable snapped and hanging low on road at {area} {loc}. Urgent safety risk!",
                    "Heavy sparks and burning smell from electric pole in {loc}, {area} — current shock danger.",
                    "Loose overhead high-tension wire touching tree branches in {area} {loc}.",
                ],
                "te-en": [
                    "{area} {loc} lo current pole daggara sparks vastunnayi, fire accident ayye chance undi!",
                    "Current wire tegi road meeda padindi {loc} {area} lo, current shock danger urgent!",
                    "Electric pole nunchi mantalu sparks ostunnayi {loc} lo, tvaraga linemen ni pampandi.",
                    "{area} {loc} lo loose wires ki short circuit avutundi chala dangerous.",
                ],
                "te": [
                    "{area} {loc} లో కరెంట్ స్తంభం వద్ద నిప్పురవ్వలు వస్తున్నాయి, వెంటనే సరిచేయండి!",
                    "విద్యుత్ తీగలు తెగి రోడ్డుపై పడ్డాయి ({area} {loc}), కరెంట్ షాక్ ప్రమాదం ఉంది.",
                ],
            },
        ),
        "Transformer Failure": (
            80,
            {
                "en": [
                    "Distribution transformer burnt with loud blast in {loc}, {area}. Whole colony in dark.",
                    "Transformer oil leaking and tripping repeatedly at {area} {loc} since {days} days.",
                    "Overloaded transformer failed in {loc}, {area}; no phase supply for 50 houses.",
                ],
                "te-en": [
                    "{area} {loc} lo transformer blast ayi kalipoyindi, motham area lo current ledu.",
                    "Maa {loc} transformer fail ayindi {days} days nunchi, kotha transformer pettandi.",
                    "{area} {loc} lo DTR nunchi smoke vastundi fuse egiripothundi.",
                ],
                "te": [
                    "{area} {loc} లో ట్రాన్స్‌ఫార్మర్ కాలిపోయింది, కాలనీ అంతా చీకటిలో ఉంది.",
                    "{loc} లో ట్రాన్స్‌ఫార్మర్ తరచుగా ట్రిప్ అవుతోంది, వెంటనే మార్చండి.",
                ],
            },
        ),
        "Streetlight Not Working": (
            48,
            {
                "en": [
                    "Street lights not working in {loc}, {area} for {days} days. Pitch dark at night.",
                    "All LED street lamps dead on main road at {area} {loc}, unsafe for women walking.",
                    "Broken streetlight pole and dark stretch near {loc}, {area}.",
                ],
                "te-en": [
                    "{loc} {area} lo street lights velagadam ledu {days} days nunchi, night chala chikati.",
                    "Main road meeda streetlight off ayindi {area} {loc} lo, accidents avutunnayi.",
                    "{loc} lo 10 street lights work avadam ledu repair cheyandi pls.",
                ],
                "te": [
                    "{area} {loc} లో వీధి దీపాలు వెలగడం లేదు, రాత్రి పూట చాలా చీకటిగా ఉంటోంది.",
                    "{loc} రోడ్డుపై వీధి లైట్లు చెడిపోయి {days} రోజులవుతోంది.",
                ],
            },
        ),
    },
    "Roads & Transport": {
        "Potholes & Damaged Road": (
            64,
            {
                "en": [
                    "Huge potholes on main road at {loc}, {area}. Two-wheelers slipping and getting injured.",
                    "Road completely damaged and full of craters in {area} {loc} for {days} days.",
                    "Deep pothole near {loc}, {area} school causing daily bike accidents.",
                ],
                "te-en": [
                    "{area} {loc} road meeda pedda pedda gunthalu (potholes) unnayi, bikes padipothunnayi.",
                    "Road motham damage ayindi {loc} {area} lo, autos kuda vellalekapotunnayi.",
                    "{loc} lo road repair chesi years ayindi, full dust and potholes.",
                ],
                "te": [
                    "{area} {loc} ప్రధాన రోడ్డుపై పెద్ద గుంతలు పడ్డాయి, వాహనదారులు పడిపోతున్నారు.",
                    "{loc} రోడ్డు పూర్తిగా దెబ్బతింది, వెంటనే మరమ్మతులు చేపట్టండి.",
                ],
            },
        ),
        "Waterlogging / Blocked Drain on Road": (
            60,
            {
                "en": [
                    "Rainwater and drain water stagnating on {loc}, {area} road. Vehicles cannot pass.",
                    "Culvert blocked causing knee-deep waterlogging at {area} {loc}.",
                    "Road submerged due to choked storm drain in {loc}, {area} for {days} days.",
                ],
                "te-en": [
                    "{loc} {area} road meeda water anta nilichipoyindi, nadavataniki kuda dari ledu.",
                    "Chinna varsham ke {area} {loc} road cheruvu la marindi, drain block ayindi.",
                    "{loc} lo road meeda muriki neeru nilichi mosquitos perugutunnayi.",
                ],
                "te": [
                    "{area} {loc} రోడ్డుపై వర్షపు నీరు నిలిచి రాకపోకలకు తీవ్ర అంతరాయం కలుగుతోంది.",
                    "{loc} లో రోడ్డుపై నీరు నిలవకుండా కాలువ పూడిక తీయండి.",
                ],
            },
        ),
        "Bus Service / Stop Issue": (
            42,
            {
                "en": [
                    "RTC bus not stopping at {loc}, {area} during morning college hours.",
                    "No bus shelter at {area} {loc} stop; passengers waiting in hot sun and rain.",
                    "Frequency of buses to {loc}, {area} reduced sharply for {days} days.",
                ],
                "te-en": [
                    "{area} {loc} daggara RTC bus aapadam ledu, students chala ibbandi padutunnaru.",
                    "Morning buses sarigga ravatam ledu {loc} {area} route lo.",
                    "{loc} bus stop lo shelter ledu, enda lo varsham lo nilabadali.",
                ],
                "te": [
                    "{area} {loc} వద్ద ఆర్టీసీ బస్సులు ఆపడం లేదు, విద్యార్థులు ఇబ్బంది పడుతున్నారు.",
                    "{loc} బస్సు స్టాప్‌లో షెల్టర్ లేక ప్రయాణికులు అవస్థలు పడుతున్నారు.",
                ],
            },
        ),
        "Traffic Signal / Speed Breaker": (
            70,
            {
                "en": [
                    "Traffic signal not working at {loc} junction, {area}. High risk of collision.",
                    "Need speed breaker near school zone in {area} {loc}; vehicles speeding recklessly.",
                    "Broken divider and missing zebra crossing at {loc}, {area}.",
                ],
                "te-en": [
                    "{area} {loc} junction lo traffic signal work cheyadam ledu, daily accidents avutunnayi.",
                    "{loc} school daggara speed breaker veyandi pls, vehicles chala fast ga vastunnayi.",
                    "Traffic jam heavy ga undi {area} {loc} daggara signal fail ayindi.",
                ],
                "te": [
                    "{area} {loc} జంక్షన్ వద్ద ట్రాఫిక్ సిగ్నల్ పనిచేయడం లేదు, ప్రమాదాలు జరుగుతున్నాయి.",
                    "{loc} పాఠశాల వద్ద స్పీడ్ బ్రేకర్ ఏర్పాటు చేయాలని విజ్ఞప్తి.",
                ],
            },
        ),
    },
    "Sanitation & Waste": {
        "Garbage Not Collected": (
            58,
            {
                "en": [
                    "Garbage not collected in {loc}, {area} for {days} days. Bins overflowing onto street.",
                    "Sanitation auto not visiting {area} {loc}; rotting waste causing unbearable stink.",
                    "Huge garbage dump piled up near {loc}, {area} attracting stray dogs and pigs.",
                ],
                "te-en": [
                    "{area} {loc} lo chetta bandi {days} days nunchi ravatam ledu, dustbin overflow avutundi.",
                    "Maa street {loc} lo garbage clear cheyadam ledu, chala kampu vastundi.",
                    "{loc} {area} corner lo chetta kuppa perigipoyindi tvaraga clean cheyandi.",
                ],
                "te": [
                    "{area} {loc} లో {days} రోజుల నుండి చెత్త సేకరణ వాహనం రావడం లేదు, దుర్వాసన వస్తోంది.",
                    "{loc} వీధిలో చెత్త కుప్పలు పేరుకుపోయాయి, వెంటనే శుభ్రం చేయండి.",
                ],
            },
        ),
        "Open Drain / Sewage Overflow": (
            76,
            {
                "en": [
                    "Sewage overflowing from open drain in {loc}, {area}. Entering houses and shops.",
                    "Blocked drainage line causing dirty sewage spill on {area} {loc} road for {days} days.",
                    "Open manhole without cover near {loc}, {area} — dangerous for children.",
                ],
                "te-en": [
                    "{loc} {area} lo drainage overflow avutundi, muriki neeru intlo ki vastundi.",
                    "Open drain clean chesi chala days ayindi {area} {loc} lo, bad smell & mosquitos.",
                    "{loc} lo manhole cover ledu, night evaraina pade chance undi urgent!",
                ],
                "te": [
                    "{area} {loc} లో డ్రైనేజీ పొంగి మురుగునీరు రోడ్డుపై ప్రవహిస్తోంది.",
                    "{loc} లో తెరిచి ఉన్న మ్యాన్‌హోల్‌పై మూత లేక ప్రమాదకరంగా ఉంది.",
                ],
            },
        ),
        "Public Toilet Unclean": (
            46,
            {
                "en": [
                    "Public toilet near {loc}, {area} is locked and filthy with no water supply.",
                    "Community toilet in {area} {loc} unusable due to lack of cleaning for {days} days.",
                ],
                "te-en": [
                    "{area} {loc} daggara public toilet chala dirty ga undi, water kuda ledu.",
                    "Bus stand pakkana {loc} toilet clean cheyadam ledu smell tattukolekapotunnam.",
                ],
                "te": [
                    "{area} {loc} వద్ద పబ్లిక్ టాయిలెట్ అపరిశుభ్రంగా ఉంది, నీటి సౌకర్యం లేదు.",
                ],
            },
        ),
        "Dead Animal / Bio Waste": (
            72,
            {
                "en": [
                    "Dead stray dog lying on road near {loc}, {area} for {days} days causing foul smell.",
                    "Medical and meat waste dumped openly behind {area} {loc}. Health hazard.",
                ],
                "te-en": [
                    "{loc} {area} road meeda dead animal padindi {days} days nunchi, evaru teeyadam ledu.",
                    "{area} {loc} pakkana chicken waste hospital waste padestunnaru chala smell.",
                ],
                "te": [
                    "{area} {loc} రోడ్డుపై చనిపోయిన జంతువు కళేబరం పడి ఉంది, వెంటనే తొలగించండి.",
                ],
            },
        ),
    },
    "Health": {
        "Hospital Doctor / Staff Shortage": (
            88,
            {
                "en": [
                    "No duty doctor available at PHC / Govt hospital in {area} {loc}. Emergency patients waiting.",
                    "Pregnant women and elderly waiting 4 hours at {loc}, {area} clinic with no doctor.",
                    "Lab technician and nurses absent at {area} {loc} urban health centre.",
                ],
                "te-en": [
                    "{area} {loc} govt hospital lo doctor leru, emergency patients chala mandhi wait chestunnaru.",
                    "PHC {loc} lo duty doctor ravatam ledu {days} days nunchi, treatment ledu.",
                    "{area} hospital lo staff sarigga ledu patient condition serious ga undi.",
                ],
                "te": [
                    "{area} {loc} ప్రభుత్వ ఆసుపత్రిలో డాక్టర్ లేరు, రోగులు తీవ్ర ఇబ్బంది పడుతున్నారు.",
                    "{loc} ప్రాథమిక ఆరోగ్య కేంద్రంలో వైద్య సిబ్బంది అందుబాటులో లేరు.",
                ],
            },
        ),
        "Medicine / Vaccine Unavailable": (
            84,
            {
                "en": [
                    "Essential fever and insulin medicines out of stock at {area} {loc} govt dispensary.",
                    "Rabies vaccine and snakebite anti-venom unavailable at {loc}, {area} hospital.",
                    "Children immunization vaccines missing in {area} {loc} health centre for {days} days.",
                ],
                "te-en": [
                    "{area} {loc} hospital lo medicines levu, bayata konukkomani rastunnaru.",
                    "Sugar BP tablets and fever syrup stock ledu {loc} health centre lo.",
                    "{area} {loc} lo dog bite injection vaccine ledu urgent ga supply cheyandi.",
                ],
                "te": [
                    "{area} {loc} ఆసుపత్రిలో అత్యవసర మందులు, వ్యాక్సిన్లు అందుబాటులో లేవు.",
                    "{loc} ప్రభుత్వ వైద్యశాలలో మందుల కొరత ఉంది, వెంటనే సరఫరా చేయండి.",
                ],
            },
        ),
        "Dengue / Mosquito Outbreak": (
            90,
            {
                "en": [
                    "Multiple dengue and viral fever cases reported in {loc}, {area}. Immediate fogging needed!",
                    "Severe mosquito menace and malaria cases rising in {area} {loc} since {days} days.",
                    "5 children hospitalized with dengue fever in {loc}, {area} — spray larvicide urgently.",
                ],
                "te-en": [
                    "{area} {loc} lo dengue fever cases chala ekkuva ayayi, urgent ga fogging cheyandi!",
                    "Dhomalu (mosquitoes) chala perigayi {loc} {area} lo, intlo andaru fever tho padukunnaru.",
                    "{loc} lo viral fever outbreak ayindi medical camp pettandi pls.",
                ],
                "te": [
                    "{area} {loc} లో డెంగ్యూ జ్వరం కేసులు పెరుగుతున్నాయి, వెంటనే ఫాగింగ్ చేయండి!",
                    "{loc} లో దోమల బెడద తీవ్రంగా ఉంది, ప్రత్యేక వైద్య శిబిరం ఏర్పాటు చేయండి.",
                ],
            },
        ),
        "Ambulance / Emergency Delay": (
            95,
            {
                "en": [
                    "108 ambulance not responding or delayed over 1 hour for accident victim at {loc}, {area}.",
                    "No ambulance available at {area} {loc} CHC to shift critical heart patient.",
                    "Emergency stretcher and oxygen missing in ambulance at {loc}, {area}.",
                ],
                "te-en": [
                    "{area} {loc} lo serious patient kosam 108 ambulance call chesthe 1 hour ayina raledu!",
                    "Emergency delivery case undi {loc} lo, ambulance driver phone lift cheyadam ledu.",
                    "{area} {loc} hospital lo ambulance oxygen cylinder khali ga undi.",
                ],
                "te": [
                    "{area} {loc} లో అత్యవసర రోగి కోసం 108 అంబులెన్స్ ఆలస్యం అవుతోంది, వెంటనే పంపండి!",
                    "{loc} వద్ద ప్రమాద బాధితులకు అంబులెన్స్ అందుబాటులో లేదు.",
                ],
            },
        ),
    },
    "Police & Safety": {
        "Theft / Chain Snatching": (
            88,
            {
                "en": [
                    "Repeated bike thefts and chain snatching incidents near {loc}, {area}. Need night patrolling.",
                    "House burglary happened last night at {area} {loc}; CCTV cameras not working.",
                    "Two mobile snatching cases reported near {loc}, {area} bus stand.",
                ],
                "te-en": [
                    "{area} {loc} lo night bike dongatanalu ekkuva ayayi, police patrolling pettandi.",
                    "Maa {loc} street lo chain snatching jarigindi, chala bhayam ga undi.",
                    "{area} {loc} lo last {days} days lo 3 thefts jarigayi action teesukondi.",
                ],
                "te": [
                    "{area} {loc} లో దొంగతనాలు, చైన్ స్నాచింగ్ పెరుగుతున్నాయి, రాత్రి గస్తీ పెంచండి.",
                    "{loc} ప్రాంతంలో ఇళ్లలో దొంగతనం జరిగింది, వెంటనే విచారణ జరపండి.",
                ],
            },
        ),
        "Eve Teasing / Harassment": (
            92,
            {
                "en": [
                    "Miscreants harassing college girls near {loc}, {area} bus stop daily.",
                    "Anti-social elements drinking and teasing women in {area} {loc} lane. Urgent police action.",
                    "Unsafe atmosphere for school girls at {loc}, {area} — deploy She Team.",
                ],
                "te-en": [
                    "{area} {loc} college daggara konthamandi rowdies ammayilanu tease chestunnaru urgent action!",
                    "Night time {loc} {area} lo alcohol taagi godavalu chestunnaru ladies ki safety ledu.",
                    "{loc} lo She Team patrolling pampandi pls chala harassment undi.",
                ],
                "te": [
                    "{area} {loc} కళాశాల వద్ద ఆకతాయిలు విద్యార్థినులను వేధిస్తున్నారు, షీ టీమ్‌ను పంపండి.",
                    "{loc} లో మహిళలకు రక్షణ లేకుండా పోయింది, తక్షణ చర్యలు తీసుకోండి.",
                ],
            },
        ),
        "Noise / Nuisance at Night": (
            65,
            {
                "en": [
                    "Loud DJ speakers blasting past midnight in {loc}, {area} disturbing patients and students.",
                    "Illegal late-night gathering and loud noise near {area} {loc} for {days} days.",
                ],
                "te-en": [
                    "{area} {loc} lo night 12 ayina loud DJ sound pedutunnaru, exams time students ki ibbandi.",
                    "{loc} lo wine shop pakkana daily godavalu nuisance ekkuva ayindi.",
                ],
                "te": [
                    "{area} {loc} లో అర్ధరాత్రి వరకు భారీ శబ్దాలతో డీజేలు పెడుతున్నారు, చర్యలు తీసుకోండి.",
                ],
            },
        ),
        "Traffic Hazard / Accident Prone": (
            90,
            {
                "en": [
                    "Major road accident spot at {loc} curve, {area} — rash driving lorries hitting bikes.",
                    "Drunk driving and overspeeding tippers near {area} {loc} school. Serious safety threat.",
                    "Illegal parking blocking emergency fire/ambulance access at {loc}, {area}.",
                ],
                "te-en": [
                    "{area} {loc} turning daggara daily accidents avutunnayi, lorries over speed lo vastunnayi!",
                    "{loc} lo wrong route driving valla pedestrians ki chala danger undi police check pettandi.",
                    "Accident jarigindi {area} {loc} daggara traffic police leru.",
                ],
                "te": [
                    "{area} {loc} మలుపు వద్ద అతివేగంతో ప్రమాదాలు జరుగుతున్నాయి, ట్రాఫిక్ పోలీసులను నియమించండి.",
                ],
            },
        ),
    },
    "Revenue": {
        "Ration Card / PDS Issue": (
            45,
            {
                "en": [
                    "Ration dealer at {loc}, {area} giving less rice weight and closing shop early.",
                    "Ration card member addition pending for {days} days at {area} {loc} sachivalayam.",
                    "Biometric e-POS failure denying monthly ration in {loc}, {area}.",
                ],
                "te-en": [
                    "{area} {loc} ration shop lo dealer sarigga rice ivvadam ledu, thakkuva thookam vestunnaru.",
                    "Maa ration card lo name add chesi {days} days ayina update kaledu {loc} lo.",
                    "{loc} PDS shop timings follow avadam ledu eppudu close untundi.",
                ],
                "te": [
                    "{area} {loc} రేషన్ దుకాణంలో తూకంలో మోసం చేస్తున్నారు, విచారణ జరపండి.",
                    "{loc} సచివాలయంలో రేషన్ కార్డు మార్పు దరఖాస్తు ఇంకా పెండింగ్‌లో ఉంది.",
                ],
            },
        ),
        "Land / Patta / Survey Record": (
            52,
            {
                "en": [
                    "Land survey and FMB correction pending for months at {area} {loc} tahsildar office.",
                    "Error in Adangal / 1B patta passbook entry for {loc}, {area} farmer.",
                    "Encroachment on government poramboke land near {area} {loc}.",
                ],
                "te-en": [
                    "{area} {loc} MRO office lo land mutation patta passbook issue {days} days nunchi pending.",
                    "Maa polam survey cheyadaniki surveyor ravatam ledu {loc} {area} lo.",
                    "Adangal lo peru thappu ga undi correct cheyandi {area} {loc}.",
                ],
                "te": [
                    "{area} {loc} తహసీల్దార్ కార్యాలయంలో భూమి సర్వే, పట్టా పాస్‌బుక్ పని పెండింగ్‌లో ఉంది.",
                    "{loc} లో అడంగల్ రికార్డులో తప్పులు సరిచేయాలని విజ్ఞప్తి.",
                ],
            },
        ),
        "Income / Caste Certificate Delay": (
            40,
            {
                "en": [
                    "Caste and income certificate application stuck at {area} {loc} MeeSeva for {days} days.",
                    "Delay in issuing residence certificate needed for college admission in {loc}, {area}.",
                ],
                "te-en": [
                    "{area} {loc} MeeSeva lo caste certificate apply chesi {days} days ayindi inka raledu.",
                    "Income certificate urgent ga kavali admission kosam {loc} sachivalayam lo approve cheyandi.",
                ],
                "te": [
                    "{area} {loc} లో కుల, ఆదాయ ధృవీకరణ పత్రాల జారీలో తీవ్ర జాప్యం జరుగుతోంది.",
                ],
            },
        ),
        "Pension Disbursal Delay": (
            55,
            {
                "en": [
                    "Old-age and widow pension not credited for {days} days in {loc}, {area}.",
                    "Disabled pension stopped without reason at {area} {loc} ward secretariat.",
                ],
                "te-en": [
                    "{area} {loc} lo musali vallaki pension {days} days nunchi ravatam ledu chala kastam.",
                    "Widow pension list nunchi peru delete ayindi {loc} lo check cheyandi pls.",
                ],
                "te": [
                    "{area} {loc} లో వృద్ధాప్య, వితంతు పెన్షన్లు అందక పేదలు ఇబ్బంది పడుతున్నారు.",
                ],
            },
        ),
    },
    "Education": {
        "School Teacher Absence": (
            54,
            {
                "en": [
                    "Maths and Science teachers absent regularly at govt high school in {loc}, {area}.",
                    "Single teacher managing 5 classes in {area} {loc} primary school for {days} days.",
                    "No English teacher posted at ZP school {loc}, {area} since start of term.",
                ],
                "te-en": [
                    "{area} {loc} govt school lo teachers sarigga ravatam ledu, pillala chaduvu padavutundi.",
                    "Primary school {loc} lo {days} days nunchi oka teacher kuda raledu.",
                    "{area} {loc} ZPHS lo maths teacher post khali ga undi.",
                ],
                "te": [
                    "{area} {loc} ప్రభుత్వ పాఠశాలలో ఉపాధ్యాయులు క్రమం తప్పకుండా రావడం లేదు.",
                    "{loc} పాఠశాలలో ఉపాధ్యాయుల కొరత వల్ల విద్యార్థుల చదువు దెబ్బతింటోంది.",
                ],
            },
        ),
        "Mid-Day Meal Quality": (
            68,
            {
                "en": [
                    "Poor quality watery sambar and undercooked rice served in mid-day meal at {loc}, {area} school.",
                    "Eggs not being distributed properly in mid-day meals at {area} {loc} govt school.",
                    "Insects found in school mid-day meal grains at {loc}, {area}.",
                ],
                "te-en": [
                    "{area} {loc} school lo mid-day meal quality chala worst ga undi, pillalu tinalekapotunnaru.",
                    "Govt school {loc} lo bhojanam lo eggs ivadam ledu, watery dal pedutunnaru.",
                    "{loc} school food hygienic ga ledu check cheyandi sir.",
                ],
                "te": [
                    "{area} {loc} పాఠశాలలో మధ్యాహ్న భోజనం నాణ్యత చాలా తక్కువగా ఉంది.",
                    "{loc} ప్రభుత్వ పాఠశాలలో విద్యార్థులకు సరిగా గుడ్లు, పోషకాహారం అందించడం లేదు.",
                ],
            },
        ),
        "Classroom / Toilet Infrastructure": (
            56,
            {
                "en": [
                    "School roof leaking and no functional girls toilet at {loc}, {area} govt school.",
                    "No benches or drinking water facility for students in {area} {loc} high school.",
                    "Broken compound wall at {loc}, {area} primary school endangering kids.",
                ],
                "te-en": [
                    "{area} {loc} school building roof leak avutundi, girls toilet kuda lock chesi undi.",
                    "School lo benches levu pillalu kinda kurchuntunnaru {loc} {area} lo.",
                    "{loc} school compound wall padipoyindi repair cheyandi.",
                ],
                "te": [
                    "{area} {loc} పాఠశాల పైకప్పు కారుతోంది, బాలికల మరుగుదొడ్లు సరిగా లేవు.",
                    "{loc} పాఠశాలలో బెంచీలు, తాగునీటి వసతి కల్పించాలని కోరుతున్నాము.",
                ],
            },
        ),
        "Scholarship / Fee Reimbursement": (
            44,
            {
                "en": [
                    "Student scholarship and fee reimbursement pending for {days} days in {area} {loc}.",
                    "College asking fees urgently because govt scholarship not released in {loc}, {area}.",
                ],
                "te-en": [
                    "{area} {loc} lo JVD scholarship fee reimbursement inka account lo padaledu.",
                    "Fee reimbursement delay valla hall ticket ivvadam ledu {loc} college lo.",
                ],
                "te": [
                    "{area} {loc} విద్యార్థులకు స్కాలర్‌షిప్, ఫీజు రీయింబర్స్‌మెంట్ నిధులు ఇంకా జమ కాలేదు.",
                ],
            },
        ),
    },
}


def _apply_noise(text: str, lang: str, rng: random.Random) -> str:
    """Inject realistic citizen text noise: typos, abbreviations, emojis, and casing."""
    if rng.random() < 0.28:
        replacements = [
            ("please", "pls"),
            ("Please", "pls"),
            ("working", "wrking"),
            ("water", "watr"),
            ("drinking", "drnking"),
            ("hospital", "hosp"),
            ("government", "govt"),
            ("Government", "govt"),
            ("electricity", "elec"),
            ("immediately", "imdtly"),
            ("ledu", "ledhu"),
            ("nunchi", "nundi"),
            ("vastundi", "ostundi"),
            ("chala", "chaala"),
            ("ibbandi", "ibbandhi"),
        ]
        old, new = rng.choice(replacements)
        text = text.replace(old, new)

    if rng.random() < 0.18:
        text = text.lower()

    if rng.random() < 0.22:
        text = f"{text} {rng.choice(EMOJIS)}"

    # Occasionally mix an English urgent tag into Telugu script complaints
    if lang == "te" and rng.random() < 0.25:
        text = f"{text} (urgent pls check)"

    return text


def _maybe_inject_pii(
    text: str, name: str, phone: str, rng: random.Random
) -> str:
    """Inject synthetic PII into ~25% of complaints to exercise PII masking."""
    roll = rng.random()
    if roll < 0.10:
        return f"{text} Contact {name} on {phone}."
    if roll < 0.17:
        email = f"{name.lower().replace(' ', '.')}99@example.com"
        return f"{text} My email is {email}, call {phone}."
    if roll < 0.23:
        aadhaar_like = (
            f"{rng.randint(2000, 9999)} {rng.randint(1000, 9999)} {rng.randint(1000, 9999)}"
        )
        return f"I am {name} (ID {aadhaar_like}). {text}"
    return text


def _paraphrase_duplicate(text: str, rng: random.Random) -> str:
    """Create a realistic near-duplicate rewording of an existing complaint."""
    prefixes = [
        "Same problem here too: ",
        "Reminder: ",
        "Sir please look into this — ",
        "Facing this issue again: ",
        "",
    ]
    suffixes = [
        " Please resolve asap!",
        " Need quick action.",
        " Still waiting for action.",
        " Many families affected.",
        "",
    ]
    reworded = text
    swaps = [
        ("for the past", "since"),
        ("chala ibbandi ga undi", "chala kastam ga undi"),
        ("vastunnayi", "ostunnayi"),
        ("ravatam ledu", "raavatledu"),
        ("urgent", "very urgent"),
        ("please", "pls"),
        ("immediately", "quickly"),
    ]
    for a, b in swaps:
        if a in reworded and rng.random() < 0.6:
            reworded = reworded.replace(a, b)
    return f"{rng.choice(prefixes)}{reworded}{rng.choice(suffixes)}".strip()


def generate_dataset(
    n_total: int = 3000,
    dup_fraction: float = 0.10,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate a reproducible dataset of ~3000 Telugu-English citizen grievances."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    base_time = datetime(2026, 11, 1, 8, 0, 0)
    n_dups = int(round(n_total * dup_fraction))
    n_unique = n_total - n_dups

    departments = list(TAXONOMY.keys())
    lang_choices = ["en", "te-en", "te"]
    lang_weights = [0.40, 0.40, 0.20]

    records: List[Dict[str, object]] = []

    for i in range(n_unique):
        dept = departments[i % len(departments)]
        sub_cats = list(TAXONOMY[dept].keys())
        sub_cat = sub_cats[(i // len(departments)) % len(sub_cats)]
        base_urg, lang_templates = TAXONOMY[dept][sub_cat]

        lang = rng.choices(lang_choices, weights=lang_weights, k=1)[0]
        template = rng.choice(lang_templates[lang])

        area = rng.choice(KURNOOL_AREAS)
        loc = rng.choice(LOCALITIES)
        days = rng.randint(1, 14)

        raw_text = template.format(area=area, loc=loc, days=days)
        noisy_text = _apply_noise(raw_text, lang, rng)

        name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        phone = f"{rng.choice(['9', '8', '7', '6'])}{rng.randint(100000000, 999999999)}"
        final_text = _maybe_inject_pii(noisy_text, name, phone, rng)

        # Urgency perturbed slightly by days & random jitter, clipped to [10, 100]
        urgency = int(np.clip(base_urg + min(days, 7) + int(np_rng.integers(-6, 7)), 10, 100))

        ts = base_time + timedelta(
            days=rng.randint(0, 29),
            hours=rng.randint(0, 23),
            minutes=rng.randint(0, 59),
        )

        records.append(
            {
                "complaint_id": f"KNL-{1001 + i}",
                "text": final_text,
                "language": lang,
                "department": dept,
                "sub_category": sub_cat,
                "area": area,
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "true_urgency": urgency,
                "duplicate_group_id": "",
                "fake_name": name,
                "fake_phone": phone,
                "_clean_base": raw_text,
            }
        )

    # Create ~10% near-duplicates tied to existing seed complaints (same issue, same area, <= 12h)
    seed_indices = rng.sample(range(len(records)), k=max(1, n_dups // 2))
    dup_counter = 0
    group_num = 1
    while dup_counter < n_dups:
        src_idx = seed_indices[(group_num - 1) % len(seed_indices)]
        src = records[src_idx]
        group_id = f"DUP-{group_num:04d}"
        if not src["duplicate_group_id"]:
            src["duplicate_group_id"] = group_id

        copies = 2 if (dup_counter + 2 <= n_dups and rng.random() < 0.35) else 1
        src_ts = datetime.strptime(str(src["timestamp"]), "%Y-%m-%d %H:%M:%S")

        for _ in range(copies):
            if dup_counter >= n_dups:
                break
            dup_text = _paraphrase_duplicate(str(src["_clean_base"]), rng)
            dup_text = _apply_noise(dup_text, str(src["language"]), rng)
            name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
            phone = f"{rng.choice(['9', '8', '7', '6'])}{rng.randint(100000000, 999999999)}"
            dup_ts = src_ts + timedelta(minutes=rng.randint(15, 360))

            records.append(
                {
                    "complaint_id": f"KNL-{1001 + len(records)}",
                    "text": _maybe_inject_pii(dup_text, name, phone, rng),
                    "language": src["language"],
                    "department": src["department"],
                    "sub_category": src["sub_category"],
                    "area": src["area"],
                    "timestamp": dup_ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "true_urgency": src["true_urgency"],
                    "duplicate_group_id": group_id,
                    "fake_name": name,
                    "fake_phone": phone,
                    "_clean_base": src["_clean_base"],
                }
            )
            dup_counter += 1
        group_num += 1

    df = pd.DataFrame(records).drop(columns=["_clean_base"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    # Re-assign sequential complaint IDs after sorting chronologically
    df["complaint_id"] = [f"KNL-{1001 + i}" for i in range(len(df))]
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Kurnool Telugu-English grievance dataset.")
    parser.add_argument("--n", type=int, default=3000, help="Total number of rows (default: 3000)")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed (default: 42)")
    parser.add_argument(
        "--out",
        type=str,
        default=os.path.join("data", "grievances.csv"),
        help="Output CSV path",
    )
    parser.add_argument(
        "--sample-out",
        type=str,
        default=os.path.join("data", "sample.csv"),
        help="200-row sample CSV path",
    )
    args = parser.parse_args()

    df = generate_dataset(n_total=args.n, seed=args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8")

    sample_df = df.sample(n=min(200, len(df)), random_state=args.seed).sort_values("timestamp")
    sample_df.to_csv(args.sample_out, index=False, encoding="utf-8")

    n_dup_rows = int((df["duplicate_group_id"] != "").sum())
    print(f"Generated {len(df)} grievances -> {args.out}")
    print(f"Saved {len(sample_df)} sample rows -> {args.sample_out}")
    print(f"Duplicate-tagged rows: {n_dup_rows} ({n_dup_rows / len(df):.1%})")
    print("Language distribution:\n", df["language"].value_counts().to_string())
    print("Department distribution:\n", df["department"].value_counts().to_string())


if __name__ == "__main__":
    main()
