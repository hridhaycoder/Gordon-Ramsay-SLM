with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

print("length of the dataset in characters", len(text))


# unique characters
chars = sorted(list(set(text)))
vocab_size = len(chars)
print("".join(chars))


# cleaning up script

text = text.replace("-","")
with open('input.txt', 'w', encoding='utf-8') as f:
    f.write(text)

