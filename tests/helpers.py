from datetime import date, timedelta

DAYS = [date(2018, 5, 1) + timedelta(days=i) for i in range(30)]


def order_amount(o):
    return sum(i["unit_price"] * i["qty"] for i in o["items"])


def prior_orders(ctx, o):
    df = ctx.orders
    return df[(df.account_id == o["account_id"]) & (df.ts < o["ts"])]


def account_and_prior_orders(ctx, o):
    return ctx.accounts.set_index("account_id").loc[o["account_id"]], prior_orders(ctx, o)


def prior_categories(hist):
    return {i["category"] for its in hist["items"] for i in its}


def _amounts(hist):
    return [order_amount({"items": its}) for its in hist["items"]]


def hist_amount_mean(hist):
    a = _amounts(hist)
    return sum(a) / len(a)


def min_amount(hist):
    return min(_amounts(hist))


def max_amount(hist):
    return max(_amounts(hist))


def own_devices(ctx, account_id):
    return list(ctx.accounts.set_index("account_id").loc[account_id].devices)


def own_cards(ctx, account_id):
    return list(ctx.accounts.set_index("account_id").loc[account_id].cards)
