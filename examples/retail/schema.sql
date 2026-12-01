PRAGMA foreign_keys = ON;
CREATE TABLE store (
    store_id TEXT PRIMARY KEY,
    city TEXT NOT NULL
);
CREATE TABLE product (
    sku TEXT PRIMARY KEY,
    category TEXT NOT NULL
);
CREATE TABLE sale (
    sale_id INTEGER PRIMARY KEY,
    sold_on TEXT NOT NULL CHECK (date(sold_on) IS NOT NULL AND date(sold_on) = sold_on),
    store_id TEXT NOT NULL REFERENCES store(store_id),
    sku TEXT NOT NULL REFERENCES product(sku),
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    price_kopecks INTEGER NOT NULL CHECK (price_kopecks >= 0)
);
