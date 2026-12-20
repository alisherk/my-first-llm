text = "Hi"
data = text.encode("utf-8")

# print(data) b'Hi'
# print(list(data)) # [72, 105] 
"""
b'Hi -> Python's way of displaying a bytes object. The b means it's bytes, not a regular string

Python displays bytes objects using the b prefix, followed by the byte sequence in single quotes. It is convenient readbale format for representing binary data as text b'Hi for text "Hi".

Cenceptually we can think of its contents as: 

01001000   01101001
   72        105

"""
# we can also create a bytes object directly from a list of integers representing byte values
data = bytes([72, 105])

print(data)        # b'Hi'
print(len(data))   # 2 bytes
print(data[0])     # 72
print(data[0:1])   # b'H'
print(data[1])     # 105
print(data[1:2])     # b'i'

for byte in data:
    print(f"{byte:08b}")
    #01001000
    #01101001

# 72 is 01001000 in binary, and in UTF-8 that byte represents uppercase H.
# 105 is 01101001 in binary, and in UTF-8 that byte represents lowercase i.