"""
A set of helper function utilities that assist with converting from binary to decimal
"""

def unsigned_bin_to_dec ( bin):
    """ Receives list of booleans in largest digit first format
     returns decimal int"""
    value = 0

    for bit_count, b in reversed(list(enumerate(bin))):
        if b == True:
            value += 2 ** (len(bin) - 1 - bit_count)
    return value

def signed_bin_to_dec ( bin):
    """ Receives list of booleans with first bool indication +/- and remaining in
    largest digit first format
     returns decimal int"""
    value = 0
    sign_bit = bin[0]
    unsigned_bin = bin[1:]
    value = unsigned_bin_to_dec(unsigned_bin)
    if sign_bit == False: value = 0-value
    return value

def bin_to_values( bin, value_bit_size, signed):
    """ Receives list of booleans
    converts list into chunks of 'value_bit_size'
     returns list of integers"""
    values = []
    chunks = [bin[x:x + value_bit_size] for x in range(0, len(bin), value_bit_size)]
    if signed == False:
        for chunk in chunks:
            value = unsigned_bin_to_dec(chunk)
            values.append(value)
    if signed == True:
        for chunk in chunks:
            value = unsigned_bin_to_dec(chunk[1:]) #exclude the first digit due to signage
            if chunk[0] == False: value = 0-value
            values.append(value)
    return values

def dec_to_bin( value, bit_size = None, signed = None):
    binary = []
    if value > 0: negative = False
    else:
        negative = True
        value = abs(value)
    remainder = value
    if bit_size == None: # if bit length is not defined
        bin_value = 1
        #find binary value to start at
        while bin_value < value:
            bin_value = bin_value * 2
        while bin_value >= 1:
            if remainder >= bin_value:
                remainder -= bin_value
                binary.append(True)
            else:
                binary.append(False)
            bin_value = bin_value/2
        if binary[0] == False: binary.pop(0) #get rid of the unnecessary leading 0 in the binary
    else: #if bit legnth is pre-defined
        bin_value = 2**(bit_size-1)
        while bin_value >= 1:
            if remainder >= bin_value:
                remainder -= bin_value
                binary.append(True)
            else:
                binary.append(False)
            bin_value = bin_value/2
    #if requesting a signed value add a bin to the start of bin array to show
    if signed == True:
        if negative == True:binary.insert(0,False)
        else:binary.insert(0,True)
    return binary

