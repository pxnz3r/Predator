# Turns one visit to the little shop into the 17 features and judges it with the saved models.

import hashlib
import math

import pandas as pd

from predator.data import CATEGORICAL_FEATURES
from predator.explain import describe_decision_path
from predator.models import DECISION_TREE, MODEL_NAMES
from predator.predict import prepare_session
from predator.preprocess import get_feature_names

# One second in the shop counts as this many seconds of real shop time,
# because the sessions in the data last minutes
TIME_SCALE = 10
MAX_VISITS = 200
MAX_SECONDS = 3600


# The page numbers come from Google Analytics history, so every page gets a preset
def make_page(page_type, page_value, bounce_rate, exit_rate):
    return {"type": page_type, "PageValues": page_value, "BounceRates": bounce_rate, "ExitRates": exit_rate}


# Only the cart and the delivery page are worth money
PAGES = {
    "home": make_page("Administrative", 0.0, 0.0, 0.02),
    "account": make_page("Administrative", 0.0, 0.0, 0.015),
    "delivery": make_page("Informational", 6.0, 0.0, 0.02),
    "about": make_page("Informational", 0.0, 0.005, 0.04),
    "lamp": make_page("ProductRelated", 0.0, 0.01, 0.03),
    "chair": make_page("ProductRelated", 0.0, 0.01, 0.035),
    "jug": make_page("ProductRelated", 0.0, 0.008, 0.03),
    "knife": make_page("ProductRelated", 0.0, 0.015, 0.045),
    "candle": make_page("ProductRelated", 0.0, 0.012, 0.04),
    "pear": make_page("ProductRelated", 0.0, 0.02, 0.05),
    "cart": make_page("ProductRelated", 80.0, 0.0, 0.02),
}

OBJECT_PAGES = ["lamp", "chair", "jug", "knife", "candle", "pear"]
PAGE_TYPES = ["Administrative", "Informational", "ProductRelated"]

# Month names spelled the way the dataset spells them. January and April
# never appear in the data, the encoder turns them into all zeros
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_NAMES = {
    "Jan": "January",
    "Feb": "February",
    "Mar": "March",
    "Apr": "April",
    "May": "May",
    "June": "June",
    "Jul": "July",
    "Aug": "August",
    "Sep": "September",
    "Oct": "October",
    "Nov": "November",
    "Dec": "December",
}


# Check the visits sent by the browser. They are outside input, so never trust them
def clean_visits(value):
    visits = []
    if not isinstance(value, list):
        return visits
    for item in value[:MAX_VISITS]:
        if not isinstance(item, dict):
            continue
        page = item.get("page")
        seconds = item.get("seconds")
        if not isinstance(page, str) or page not in PAGES:
            continue
        # True and False count as numbers in Python, so refuse them by name
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
            continue
        if isinstance(seconds, float) and not math.isfinite(seconds):
            continue
        seconds = min(max(seconds, 0), MAX_SECONDS)
        visits.append({"page": page, "seconds": float(seconds)})
    return visits


# Build the 17 features of the session from the pages that were opened
def make_session(visits, returning, today, model_info):
    session = dict(model_info["default_values"])

    for page_type in PAGE_TYPES:
        session[page_type] = 0
        session[page_type + "_Duration"] = 0.0
    totals = {"PageValues": 0.0, "BounceRates": 0.0, "ExitRates": 0.0}

    for visit in visits:
        page = PAGES[visit["page"]]
        session[page["type"]] += 1
        session[page["type"] + "_Duration"] += visit["seconds"] * TIME_SCALE
        for name in totals:
            totals[name] += page[name]

    # The page numbers are averages over the pages seen
    for name in totals:
        if len(visits) > 0:
            session[name] = totals[name] / len(visits)
        else:
            session[name] = 0.0

    session["SpecialDay"] = 0.0
    session["Month"] = MONTHS[today.month - 1]
    session["Weekend"] = today.weekday() >= 5
    if returning:
        session["VisitorType"] = "Returning_Visitor"
    else:
        session["VisitorType"] = "New_Visitor"
    return session


# The probability one model gives to these visits
def probability_of(pipeline, visits, returning, today, model_info):
    session = prepare_session(make_session(visits, returning, today, model_info))
    return float(pipeline.predict_proba(session)[0, 1])


# Split a tree column like "Month_Nov" into ("Month", "Nov")
def split_name(name):
    for feature in CATEGORICAL_FEATURES:
        if name.startswith(feature + "_"):
            return feature, name.replace(feature + "_", "", 1)
    return name, ""


# Write a number of seconds the visitor can understand
def seconds_text(seconds):
    if seconds == 1:
        return "1 second"
    return f"{round(seconds, 1):g} seconds"


# The question the tree asks, in plain words. "Yes" always means the thing in
# the question is true, which for numbers means above the limit
def ask_question(name, limit):
    feature, category = split_name(name)
    if feature == "Month":
        return f"Is it {MONTH_NAMES.get(category, category)}?"
    if feature == "VisitorType":
        if category == "Returning_Visitor":
            return "Have you been here before?"
        return f"Are you a {category.replace('_', ' ').lower()}?"
    if feature == "Weekend":
        return "Is it the weekend?"
    if feature == "TrafficType":
        return f"Did you arrive through traffic source {category}?"
    if feature == "Region":
        return f"Are you in region {category}?"
    if feature == "Browser":
        return f"Are you using browser {category}?"
    if feature == "OperatingSystems":
        return f"Are you using operating system {category}?"

    if feature == "PageValues":
        if limit < 1:
            return "Were the pages you opened worth any money?"
        return f"Was your average page value above {limit:.2f}?"
    if feature == "BounceRates":
        return f"Do people often leave at once from your pages (bounce rate above {limit:.4f})?"
    if feature == "ExitRates":
        return f"Are your pages ones people often quit on (exit rate above {limit:.4f})?"

    places = {
        "Administrative_Duration": "on the home or account page",
        "Informational_Duration": "on the delivery or about page",
        "ProductRelated_Duration": "on the objects and the cart",
    }
    if feature in places:
        # The limit is in shop seconds, show it in the visitor's own seconds
        own_limit = limit / TIME_SCALE
        if own_limit < 0.5:
            return f"Did you spend any time {places[feature]}?"
        return f"Did you spend more than {seconds_text(own_limit)} {places[feature]}?"

    counts = {
        "Administrative": "home or account",
        "Informational": "delivery or about",
        "ProductRelated": "object or cart",
    }
    if feature in counts:
        if limit < 1:
            return f"Did you open any {counts[feature]} page?"
        return f"Did you open {counts[feature]} pages more than {int(limit)} times?"
    return f"Was {feature} above {limit:.2f}?"


# What one step of the path says about the visitor
def describe_clue(name, limit, yes):
    feature, category = split_name(name)
    if feature == "Month":
        month = MONTH_NAMES.get(category, category)
        if yes:
            return f"You came in {month}"
        return f"It is not {month}"
    if feature == "PageValues":
        if limit < 1:
            if yes:
                return "You opened pages that usually lead to a sale"
            return "Nothing you opened usually leads to a sale"
        if yes:
            return "The pages you opened were worth a lot"
        return "The pages you opened were not worth much"
    if feature == "BounceRates":
        if yes:
            return "Your pages are ones people often leave at once"
        return "Your pages are ones people rarely leave at once"
    if feature == "ExitRates":
        if yes:
            return "Your pages are ones people often quit on"
        return "Your pages are ones people rarely quit on"

    # For everything else the question and the answer say it best
    if yes:
        return ask_question(name, limit) + " Yes."
    return ask_question(name, limit) + " No."


# Follow the Decision Tree from the top and keep every step
def trace_path(tree_pipeline, session):
    tree = tree_pipeline.named_steps["model"].tree_
    names = get_feature_names(tree_pipeline)
    # sklearn trees compare numbers as float32, so we do the same
    values = tree_pipeline.named_steps["preprocess"].transform(session)[0].astype("float32")
    details = describe_decision_path(tree_pipeline, session)

    path = []
    clues = []
    node = 0
    step = 0
    while tree.feature[node] >= 0:
        column = tree.feature[node]
        name = names[column]
        limit = float(tree.threshold[node])
        yes = bool(values[column] > limit)
        if yes:
            child = tree.children_right[node]
            answer = "Yes"
            other_answer = "No"
        else:
            child = tree.children_left[node]
            answer = "No"
            other_answer = "Yes"

        # Share of buyers in the node before and after answering
        before = float(tree.value[node][0][1] / tree.value[node][0].sum())
        after = float(tree.value[child][0][1] / tree.value[child][0].sum())
        path.append(
            {
                "feature": split_name(name)[0],
                "question": ask_question(name, limit),
                "detail": details[step],
                "answer": answer,
                "other_answer": other_answer,
                "before": before,
                "after": after,
            }
        )
        clues.append({"text": describe_clue(name, limit, yes), "change": after - before})
        node = child
        step += 1
    return path, clues


# The three steps that moved the probability the most, biggest first
def biggest_clues(clues):
    ranked = []
    for i in range(len(clues)):
        if clues[i]["change"] != 0:
            ranked.append((abs(clues[i]["change"]), -i, clues[i]))
    ranked.sort(reverse=True)

    biggest = []
    for item in ranked[:3]:
        biggest.append(item[2])
    return biggest


# The same visit without one page
def without_page(visits, page):
    kept = []
    for visit in visits:
        if visit["page"] != page:
            kept.append(visit)
    return kept


# The same visit with the time on every object multiplied
def with_object_time(visits, factor):
    changed = []
    for visit in visits:
        seconds = visit["seconds"]
        if visit["page"] in OBJECT_PAGES:
            seconds = min(seconds * factor, MAX_SECONDS)
        changed.append({"page": visit["page"], "seconds": seconds})
    return changed


# Total visitor seconds spent on the objects
def object_seconds(visits):
    total = 0.0
    for visit in visits:
        if visit["page"] in OBJECT_PAGES:
            total += visit["seconds"]
    return total


# Every single change we are willing to try, as (what to do, new visits)
def possible_changes(visits, caught):
    removals = []
    seen = []
    for visit in visits:
        if visit["page"] not in seen:
            seen.append(visit["page"])
    # The cart is the most telling, the home page is the least natural to skip
    if "cart" in seen:
        removals.append(("Never open the cart", without_page(visits, "cart")))
    for page in seen:
        if page != "cart" and page != "home":
            removals.append((f"Skip the {page} page", without_page(visits, page)))
    if "home" in seen:
        removals.append(("Skip the home page", without_page(visits, "home")))

    cart = []
    if "cart" not in seen:
        cart.append(("Open the cart for 5 seconds", visits + [{"page": "cart", "seconds": 5.0}]))

    times = []
    old = object_seconds(visits)
    if old > 0:
        if caught:
            factors = [0.5, 0.2]
        else:
            factors = [2, 4]
        for factor in factors:
            changed = with_object_time(visits, factor)
            new = object_seconds(changed)
            text = f"Spend {seconds_text(new)} on the objects instead of {seconds_text(old)}"
            times.append((text, changed))

    if caught:
        return removals + cart + times
    return cart + times + removals


# The first single change that flips the verdict of the Decision Tree
def find_escape(tree_pipeline, visits, returning, today, model_info, caught):
    for text, changed in possible_changes(visits, caught):
        if len(changed) == 0:
            continue
        probability = probability_of(tree_pipeline, changed, returning, today, model_info)
        if (probability >= 0.5) != caught:
            if caught:
                ending = " and you would have escaped."
            else:
                ending = " and I would have had you."
            return {"text": text + ending, "probability": probability}
    return None


# 60 digits made from the session values, the same visit gives the same digits
def make_iris(session):
    text = ""
    for name in sorted(session):
        text += f"{name}={session[name]};"
    number = int(hashlib.sha512(text.encode()).hexdigest(), 16)
    return str(number).zfill(155)[-60:]


# Judge one visit and collect everything the page shows
def judge_visits(visits, returning, today, model_info, models, visit_id=""):
    visits = clean_visits(visits)
    returning = bool(returning)
    tree_pipeline = models[DECISION_TREE]
    session_values = make_session(visits, returning, today, model_info)
    session = prepare_session(session_values)

    probability = float(tree_pipeline.predict_proba(session)[0, 1])
    caught = probability >= 0.5
    path, clues = trace_path(tree_pipeline, session)

    # The probability after each click
    # All the steps go to the model in one table, which is much faster than one by one
    replay = []
    total = 0.0
    if len(visits) > 0:
        rows = []
        for i in range(len(visits)):
            rows.append(prepare_session(make_session(visits[: i + 1], returning, today, model_info)))
        so_far = tree_pipeline.predict_proba(pd.concat(rows))[:, 1]
        for i in range(len(visits)):
            total += visits[i]["seconds"]
            replay.append(
                {
                    "page": visits[i]["page"],
                    "seconds": visits[i]["seconds"],
                    "probability": float(so_far[i]),
                }
            )

    pack = []
    for model_name in MODEL_NAMES:
        model_probability = float(models[model_name].predict_proba(session)[0, 1])
        pack.append(
            {"name": model_name, "probability": model_probability, "caught": model_probability >= 0.5}
        )

    return {
        "id": str(visit_id),
        "seconds": round(total, 1),
        "probability": probability,
        "caught": caught,
        "replay": replay,
        "path": path,
        "clues": biggest_clues(clues),
        "escape": find_escape(tree_pipeline, visits, returning, today, model_info, caught),
        "pack": pack,
        "iris": make_iris(session_values),
    }
