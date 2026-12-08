#!/usr/bin/env python3
import json
import ast
import re
import pickle

class z80_dis:
    def __init__(self):
        GENERATOR = self.load_opcodes('z80_disassembler.json')
        self.CB_SET = GENERATOR.get("CB")
        self.ED_SET = GENERATOR.get("ED")
        self.DD_SET = GENERATOR.get("DD")
        self.FD_SET = GENERATOR.get("FD")
        self.DD_CB_SET = GENERATOR.get("DD CB")
        self.FD_CB_SET = GENERATOR.get("FD CB")
        self.MAIN_SET = GENERATOR.get("OTHER")
        del GENERATOR
        self.RAM = ["00"] * 65536

    def save_ram(self, filename):
        if not filename.endswith('.pkl'):
            filename = filename + '.pkl'
        with open(filename, 'wb') as f:
            pickle.dump(self.RAM, f)
    
    def load_ram(self, filename):
        if not filename.endswith('.pkl'):
            filename = filename + '.pkl'
        with open(filename, 'rb') as f:
            self.RAM = pickle.load(f)

    def load_opcodes(self, json_path):
        """Load opcodes from the distilled JSON file."""
        with open(json_path, 'r') as f:
            return json.load(f)
    
    def put_byte(self, address, value):
        if address < 0 or address > 0xffff:
            return "Error: Address out of range."
        if value < 0 > 0xff:
            return "Error: Value to store out ot of range."
        self.RAM[address]=f'{value:02X}'
        return "OK"

    def resolve_partial_fstring(self, template_str, local_vars=None):
        import __main__
        globals_dict = {**local_vars}
        namespace = {**globals_dict}    
        missing_count = 0
        good = False
        backup=template_str
        def replacer(node):
            nonlocal missing_count
            if isinstance(node, ast.FormattedValue):
                expr_source = ast.unparse(node.value)
                try:
                    code = compile(expr_source, '<string>', 'eval')
                    val = eval(code, namespace)
                    return str(val)
                except NameError:
                    missing_count += 1
                    return f"{{{expr_source}}}"
            elif isinstance(node, ast.Constant):
                return str(node.value)
            elif isinstance(node, ast.JoinedStr):
                return "".join(replacer(n) for n in node.values)
            return ast.unparse(node)
        try:
            parsed = ast.parse(f"f'{template_str}'", mode='eval')
            resolved_string = replacer(parsed.body)
            if missing_count == 0:
                good = True
                backup = resolved_string
                #print(f"replacer... {resolved_string}")
                resolved_string=f'{eval(resolved_string):02X}'
            return resolved_string, good
        except SyntaxError as e:
            #print(f"Fuck! {good} {e}")
            pass
        except NameError as e:
            #print(f"Fuck! {good} {e}")
            pass
        except Exception as e:
            #print(f"Fuck! {good} {e}")
            pass
        return backup, good

    def fill_out(self, ob, cotxt):
        # each string in the json object needs to be processed.
        mnemonic=ob.get("mnemonic")
        description=ob.get("description")
        bytes=ob.get("bytes")
        new_mnemonic,junk = self.resolve_partial_fstring(mnemonic,cotxt)
        new_description,junk = self.resolve_partial_fstring(description,cotxt)
        new_bytes = []
        for i in bytes:
            op, solved, register8, register16, bit, secondregister8, lowbyte, highbyte, PC = i

            #if lowbyte or highbyte or PC:
            if not solved:
                nb,solved=self.resolve_partial_fstring(op, cotxt)
                na=[nb, solved, register8, register16, bit, secondregister8, lowbyte, highbyte, PC]
                new_bytes.append(na)
            else:
                new_bytes.append(i)
        #return new object
        no = {
            "bytes": new_bytes,
            "description": new_description,
            "mnemonic": new_mnemonic
        }
        return no

    def search_code(self, mem, data):
        _data = data.strip().split(" ")
        data = " ".join(_data)
        m=str(mem)
        ml=str(mem & 0xff)
        mh=str((mem & 0xff00) >> 4)
        _p = f"{eval(m):04X}"
        GEN = self.MAIN_SET
        if data.startswith("CB"):
            GEN = self.CB_SET
            #print("CB SET")
        elif data.startswith("ED"):
            GEN = self.ED_SET
            #print("ED SET")
        elif data.startswith("DD CB"):
            GEN = self.DD_CB_SET
            #print("DD CB SET")
        elif data.startswith("FD CB"):
            GEN = self.FD_CB_SET
            #print("FD CB SET")
        elif data.startswith("DD"):
            GEN = self.DD_SET
            #print("DD SET")
        elif data.startswith("FD"):
            GEN = self.FD_SET
            #print("FD SET")
        #else:
        #    print("Main Set")
        
        for i in GEN:
            bites=i.get('bytes')
            # 1: get/build a set of possible matches
            # 2: pick the best one
            # 3: yes, this sucks.

            MATCHER = []
            l="??"
            h="??"
            _po="????"
            for x, item in enumerate(bites):
                op, solved, register8, register16, bit, secondregister8, lowbyte, highbyte, PC = item
                if lowbyte:
                    # set l to current byte indexed by x
                    # set _p to PC offset
                    l = _data[x]
                    _po = f'{eval(f"(0x{_p} + 2) + (0x{l}|0xff00 if 0x{l} & 0x80 else 0x{l}) & 0xffff"):04X}'
                if highbyte:
                    # set h  to current byte indexed by x
                    h = _data[x]
                if PC:
                    # set h and l to PC
                    l = ml
                    h = mh
                # resolve missing parts
            slap = self.fill_out(i, {"l": l, "h": h, "_p": _p, "_po": _po})
            butes=slap.get('bytes')
            for _item in butes:
                op, solved, register8, register16, bit, secondregister8, lowbyte, highbyte, PC = _item
                MATCHER.append(op)
            # bytes all match?
            compare = " ".join(MATCHER)
            #print(l,h,_p)
            #print("Does", compare, "=", data, "?")
            if data.startswith(compare):
                # WE GOT IT!
                count = len(bites)-1
                mnemonic = slap.get('mnemonic')
                description = slap.get('description')
                return(_p, count, mnemonic, description)
        # no match!
        mnemonic = f"defb 0{_data[0]}h"
        description = "Not an instruction"
        return(_p, 0, mnemonic, description)


    def is_valid_hex_pairs(self ,s: str) -> bool:
        if not s:
            return True
        pattern = r'^([0-9A-F]{2} )*[0-9A-F]{2}$'
        return bool(re.fullmatch(pattern, s))

    def load_up(self, hexi):
        with open(hexi, 'rb') as f:
            return f.read().decode('utf-8')

    def load_txt_hex_to_RAM(self, what, address):
        if address < 0 or address > 0xffff:
             raise Exception("Address out of range.")
        sample = self.load_up(what)
        sample = sample.strip()
        if not self.is_valid_hex_pairs(sample):
            raise Exception("Invalid file format.")
        stuff = sample.split()
        bytes_total = len(stuff)
        endpos = address+bytes_total
        if endpos > 0xffff:
            raise Exception("Image size of {bytes_total} does not fit at address {address}.")
        for i, d in enumerate(stuff):
            self.RAM[i+address] = d

    def read_up(self, hexi):
        with open(hexi, 'rb') as f:
            return f.read()

    def load_binary_to_RAM(self, what, address, offset, length):
        if address < 0 or address > 0xffff:
             raise Exception("Address out of range.")
        bsample = self.read_up(what)
        sample = ' '.join(f'{b:02X}' for b in bsample)
        #print(sample)
        sample = sample.strip()
        if not self.is_valid_hex_pairs(sample):
            raise Exception("Invalid file format.")
        stuff = sample.split()
        bytes_total = len(stuff)
        if offset > bytes_total:
             raise Exception("Offset exceeds file length.")
        stuff=stuff[offset:]
        bytes_total = len(stuff)
        if length is None:
            length = bytes_total
        stuff=stuff[:length]
        bytes_total = len(stuff)
        endpos = address+bytes_total
        if endpos > 0xffff:
            raise Exception("Size of {bytes_total} does not fit at address {address}.")
        for i, d in enumerate(stuff):
            self.RAM[i+address] = d

    def get_RAM_byte(self, address=0, how_much=1):
        ate = 0
        ahead = 0 # how many to consume
        collector = []
        stuff = self.RAM

        if address < 0 or address > 0xffff:
            collector.append("address out of range")
            return {"bytes_disassembled": ate, "code": collector}
        addr = address            
        stuff = stuff[addr:]

        # How many *LINES* of disassembly to produce. No matter the int, will at least produce 1 line.
        if how_much is None:
            how_much = 1
        
        for i in range(0, len(stuff)):
            ate += 1
            m = str(addr+(i))
            location = f"{eval(m):04X}"
            ahead = 0
            mnemonic = f"defb 0{stuff[i]}h"
            description = "Not an instruction"
            #location, ahead, mnemonic, description = self.search_code((addr+(i)), tchunk)
            how_much -= 1
            q=f"{location}:\t{mnemonic}\t; {description}"
            collector.append(q)
            if how_much < 1:
                return {"bytes_disassembled": ate+ahead, "code": collector}
        return {"bytes_disassembled": ate, "code": collector}

    def disassemble_RAM(self, address=0, how_much=1):
        """
            address: Where in memory to start.
            how_much: How many lines of disassembly to produce. Specifying None will do the whole file. Anything less than 2 will produce 1 line. Default is 1 line.
        """
        ate = 0
        ahead = 0 # how many to consume
        collector = []
        # Where in memory
        addr = address
        stuff = self.RAM

        if addr < 0 or addr > 0xffff:
            collector.append("address out of range")
            return {"bytes_disassembled": ate, "code": collector}
        
        # How many bytes to skip ahead
        stuff=stuff[addr:]
        # How many *LINES* of disassembly to produce. No matter the int, will at least produce 1 line.
        if how_much is None:
            how_much =  0x10000
        
        for i in range(0, len(stuff)):
            if ahead == 0:
                ate += 1
                chunk = stuff[i : i + 5]
                tchunk= " ".join(chunk)
                location, ahead, mnemonic, description = self.search_code((addr+(i)), tchunk)
                how_much -= 1
                q = f"{location}:\t{mnemonic}\t; {description}"
                collector.append(q)
                if how_much < 1:
                    return {"bytes_disassembled": ate+ahead, "code": collector}
            else:
                ahead = ahead-1
                ate += 1
        return {"bytes_disassembled": ate, "code": collector}

    def get_file_byte(self, what, address=None, skip_ahead=None, how_much=1):
        ate = 0
        ahead = 0 # how many to consume
        collector = []
        # Where in memory the image is located
        addr = address
        if addr == None:
            addr = 0
        sample=self.load_up(what)
        sample = sample.strip()
        if not self.is_valid_hex_pairs(sample):
            collector.append("Invalid file format.")
            return {"image_size": bytes_total, "bytes_disassembled": ate, "code": collector}
        stuff = sample.split()
        bytes_total = len(stuff)

        if addr < 0 or (addr+bytes_total) > 0xffff or bytes_total == 0:
            if bytes_total == 0:
                collector.append("Empty file.")
            else:
                collector.append("address out of range")
            return {"image_size": bytes_total, "bytes_disassembled": ate, "code": collector}
        # How many bytes to skip ahead
        if skip_ahead is not None:
            stuff=stuff[skip_ahead:]
            if skip_ahead < 0:
                if (bytes_total+skip_ahead) < 0:
                    skip_ahead = -bytes_total
                addr += bytes_total # (addr + bytes_total) + skip_ahead
            addr += skip_ahead
        # How many *LINES* of disassembly to produce. No matter the int, will at least produce 1 line.
        if how_much is None:
            how_much =  len(stuff)
        
        for i in range(0, len(stuff)):
            ate += 1
            m = str(addr+(i))
            location = f"{eval(m):04X}"
            ahead = 0
            mnemonic = f"defb 0{stuff[i]}h"
            description = "Not an instruction"
            #location, ahead, mnemonic, description = self.search_code((addr+(i)), tchunk)
            how_much -= 1
            q=f"{location}:\t{mnemonic}\t; {description}"
            collector.append(q)
            if how_much < 1:
                return {"image_size": bytes_total, "bytes_disassembled": ate+ahead, "code": collector}
        return {"image_size": bytes_total, "bytes_disassembled": ate, "code": collector}
        
    def disassemble_file(self, what, address=None, skip_ahead=None, how_much=1):
        """
            what: Is the file name containng the image as hex bytes spearated by a space, all on one line.
            address: Where in memory the image is located.
            skip_ahead: How many bytes offset in the image to start disassembly. Default is 0
            how_much: How many lines of disassembly to produce. Specifying None will do the whole file. Anything less than 2 will produce 1 line. Default is 1 line.
        """
        ate = 0
        ahead = 0 # how many to consume
        collector = []
        # Where in memory the image is located
        addr = address
        if addr == None:
            addr = 0
        sample=self.load_up(what)
        sample = sample.strip()
        if not self.is_valid_hex_pairs(sample):
            collector.append("Invalid file format.")
            return {"image_size": bytes_total, "bytes_disassembled": ate, "code": collector}
        #print(sample[:86])
        stuff = sample.split()
        #print(stuff[:29])
        bytes_total = len(stuff)

        if addr < 0 or (addr+bytes_total) > 0xffff or bytes_total == 0:
            if bytes_total == 0:
                collector.append("Empty file.")
            else:
                collector.append("address out of range")
            return {"image_size": bytes_total, "bytes_disassembled": ate, "code": collector}
        # How many bytes to skip ahead
        if skip_ahead is not None:
            stuff=stuff[skip_ahead:]
            if skip_ahead < 0:
                if (bytes_total+skip_ahead) < 0:
                    skip_ahead = -bytes_total
                addr += bytes_total # (addr + bytes_total) + skip_ahead
            addr += skip_ahead
        #print(stuff[:29])

        # How many *LINES* of disassembly to produce. No matter the int, will at least produce 1 line.
        if how_much is None:
            how_much =  len(stuff)
        
        for i in range(0, len(stuff)):
            if ahead == 0:
                ate += 1
                chunk = stuff[i : i + 5]
                #print(chunk)
                tchunk= " ".join(chunk)
                location, ahead, mnemonic, description = self.search_code((addr+(i)), tchunk)
                how_much -= 1
                #print(chunk,mnemonic)
                q=f"{location}:\t{mnemonic}\t; {description}"
                collector.append(q)
                if how_much < 1:
                    return {"image_size": bytes_total, "bytes_disassembled": ate+ahead, "code": collector}
            else:
                ahead = ahead-1
                ate += 1
        return {"image_size": bytes_total, "bytes_disassembled": ate, "code": collector}

    def load_up(self, hexi):
        with open(hexi, 'rb') as f:
            return f.read().decode('utf-8')



            


if __name__ == '__main__':

    def testcase(dis, address, skip_ahead=None, how_much=None):
        v = dis.disassemble_file("sample_data.txt", address, skip_ahead=skip_ahead, how_much=how_much)
        #v = dis.get_file_byte("sample_data.txt", address, skip_ahead=skip_ahead, how_much=how_much)
        amt=v.get("image_size")
        total=v.get("bytes_disassembled")
        code=v.get("code")
        l=len(code)
        print(f"\nTested tuple: ({address},{skip_ahead},{how_much})")
        #
        #if l < 6:
        #    print(code)
        #else:
        #    print(code[:3]+code[-3:])
        #    print("...truncted for readabliity...")
        for i in code:
            print(i)
        print(f"{total} Bytes of {amt} Disassembled")

    # (address, offset, lines)
    # big don't do it, tested (None, None, None),
    testcases = [
        (None, None, None)
        #(0,0,1),
        #(0,0,0),
        #(0,3,1),
        #(0,3,2),
        #(0,0,0),
        #(0,-1,0),
        #(0xffff,0,1),
        #(0xf700,0,1),
        #(0xf700,0x7ff,1),
        #(0,0,None),              # how_much=None (whole file)
        #(0,0,999999),            # how_much very large
        #(0,2048,1),              # skip_ahead at exact byte count
        #(0,2040,20),             # skip_ahead + how_much exceeds file
        #(0,-3000,1),             # skip_ahead negative beyond file
        #(0x10000,0,1),           # address overflow (0x10000)
        #(0,0,0),                 # how_much=0 (should return 0,0,[])
        #(0,0,-5),                # how_much negative
        #(0,None,1),              # skip_ahead=None (explicit)
        #(0,0,1),                 # how_much=1 (explicit, same as default)
        #(0xffff,0,None),         # address at max, whole file
        #(0xffff,0,0),            # address at max, how_much=0
        #(0,0,0),                 # empty result expected
        #(0,0x800,1),             # skip_ahead at 2048 (image_size)
        #(0,0x801,1),             # skip_ahead beyond image
        #(0,0,2),                 # how_much=2 (two lines)
        #(0,0,3),                 # how_much=3 (three lines)
        #(0,1,1),                 # skip_ahead=1, one line
        #(0,1,2),                 # skip_ahead=1, two lines
        #(0,100,1),               # skip_ahead=100, one line
        #(0,1000,1),              # skip_ahead=1000, one line
        #(0x7000,0,1),            # address in middle of 64K
        #(0x8000,0,1),            # address at 32K boundary
        #(0xf000,0,1),            # address near end of 64K
        #(0xf800,0,1),            # address at 60K (might overflow with 2048-byte file)
        #(0xf700,0,None),         # address at 0xf700, whole file
        #(0,0,0),                 # another how_much=0 test
        #(0,-1,None),             # skip_ahead=-1, whole file
        #(0,0x7ff,1),             # skip_ahead at last byte
        #(0,0x7fe,2),             # skip_ahead at second-to-last, two lines

    ]

    dis = z80_dis()
    #for a,b,c in testcases:
    #    testcase(dis, a, b, c)
    dis.load_binary_to_RAM("BOOTPURE.ROM",0x0000,0x0000,None)
