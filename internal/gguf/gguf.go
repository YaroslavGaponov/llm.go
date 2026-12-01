package gguf

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"syscall"
)

const (
	Magic            = "GGUF"
	DefaultAlignment = 32

	TypeUint8   uint32 = 0
	TypeInt8    uint32 = 1
	TypeUint16  uint32 = 2
	TypeInt16   uint32 = 3
	TypeUint32  uint32 = 4
	TypeInt32   uint32 = 5
	TypeFloat32 uint32 = 6
	TypeBool    uint32 = 7
	TypeString  uint32 = 8
	TypeArray   uint32 = 9
	TypeUint64  uint32 = 10
	TypeInt64   uint32 = 11
	TypeFloat64 uint32 = 12
)

type GGUFHEADER struct {
	Magic           string
	Version         uint32
	TensorCount     uint64
	MetadataKVCount uint64
}

type Metadata struct {
	Key   string
	Type  uint32
	Value any
}

type Tensor struct {
	Name       string
	Dimensions []uint64
	Type       uint32
	Offset     uint64
}

type GGUF struct {
	file  *os.File
	image []byte

	pos        int
	dataOffset int
	alignment  uint64

	Header   GGUFHEADER
	Metadata map[string]any
	Tensors  []Tensor
}

func Open(fileName string) (*GGUF, error) {
	file, err := os.Open(fileName)
	if err != nil {
		return nil, err
	}

	info, err := file.Stat()
	if err != nil {
		file.Close()
		return nil, err
	}

	if info.Size() <= 0 {
		file.Close()
		return nil, fmt.Errorf("empty GGUF file")
	}

	if uint64(info.Size()) > uint64(MaxInt()) {
		file.Close()
		return nil, fmt.Errorf("file too large")
	}

	image, err := syscall.Mmap(
		int(file.Fd()),
		0,
		int(info.Size()),
		syscall.PROT_READ,
		syscall.MAP_SHARED,
	)
	if err != nil {
		file.Close()
		return nil, err
	}

	g := &GGUF{
		file:      file,
		image:     image,
		alignment: DefaultAlignment,
		Metadata:  make(map[string]any),
	}

	if err := g.Parse(); err != nil {
		g.Close()
		return nil, err
	}

	return g, nil
}

func MaxInt() int {
	return int(^uint(0) >> 1)
}

func (g *GGUF) Close() error {
	var err error

	if g.image != nil {
		err = syscall.Munmap(g.image)
		g.image = nil
	}

	if g.file != nil {
		if closeErr := g.file.Close(); err == nil {
			err = closeErr
		}
		g.file = nil
	}

	return err
}

// --------------------------------------------------
// Parsing
// --------------------------------------------------

func (g *GGUF) Parse() error {
	if err := g.readHeader(); err != nil {
		return err
	}

	if err := g.readMetadata(); err != nil {
		return err
	}

	if err := g.readTensors(); err != nil {
		return err
	}

	if err := g.align(); err != nil {
		return err
	}

	g.dataOffset = g.pos

	return g.validateTensors()
}

func (g *GGUF) readHeader() error {
	magic, err := g.read(4)
	if err != nil {
		return err
	}

	g.Header.Magic = string(magic)

	if g.Header.Magic != Magic {
		return fmt.Errorf("invalid GGUF magic: %q", g.Header.Magic)
	}

	if g.Header.Version, err = g.readUint32(); err != nil {
		return err
	}

	if g.Header.Version != 2 && g.Header.Version != 3 {
		return fmt.Errorf("unsupported GGUF version: %d", g.Header.Version)
	}

	if g.Header.TensorCount, err = g.readUint64(); err != nil {
		return err
	}

	if g.Header.MetadataKVCount, err = g.readUint64(); err != nil {
		return err
	}

	// Every metadata entry requires at least a key length,
	// key byte and value type.
	if g.Header.MetadataKVCount > uint64((len(g.image)-g.pos)/13) {
		return fmt.Errorf("invalid metadata count")
	}

	if g.Header.TensorCount > uint64((len(g.image)-g.pos)/33) {
		return fmt.Errorf("invalid tensor count")
	}

	return nil
}

func (g *GGUF) readMetadata() error {
	for i := uint64(0); i < g.Header.MetadataKVCount; i++ {
		key, err := g.readString()
		if err != nil {
			return err
		}

		typ, err := g.readUint32()
		if err != nil {
			return err
		}

		value, err := g.readValue(typ)
		if err != nil {
			return fmt.Errorf("metadata %q: %w", key, err)
		}

		g.Metadata[key] = value
	}

	// Alignment is a metadata value, default is 32.
	if value, ok := g.Metadata["general.alignment"]; ok {
		v, ok := value.(uint32)
		if !ok {
			return fmt.Errorf("general.alignment must be uint32")
		}

		if v == 0 || v&(v-1) != 0 {
			return fmt.Errorf("invalid alignment: %d", v)
		}

		g.alignment = uint64(v)
	}

	return nil
}

func (g *GGUF) readTensors() error {
	for i := uint64(0); i < g.Header.TensorCount; i++ {
		var tensor Tensor

		name, err := g.readString()
		if err != nil {
			return err
		}

		tensor.Name = name

		nDims, err := g.readUint32()
		if err != nil {
			return err
		}

		if nDims == 0 || nDims > 4 {
			return fmt.Errorf("invalid dimensions for tensor %q: %d", name, nDims)
		}

		tensor.Dimensions = make([]uint64, nDims)

		for j := range tensor.Dimensions {
			tensor.Dimensions[j], err = g.readUint64()
			if err != nil {
				return err
			}

			if tensor.Dimensions[j] == 0 {
				return fmt.Errorf("zero dimension in tensor %q", name)
			}
		}

		tensor.Type, err = g.readUint32()
		if err != nil {
			return err
		}

		tensor.Offset, err = g.readUint64()
		if err != nil {
			return err
		}

		g.Tensors = append(g.Tensors, tensor)
	}

	return nil
}

// --------------------------------------------------
// Metadata values
// --------------------------------------------------

func (g *GGUF) readValue(typ uint32) (any, error) {
	switch typ {
	case TypeUint8:
		v, err := g.read(1)
		if err != nil {
			return nil, err
		}
		return v[0], nil

	case TypeInt8:
		v, err := g.read(1)
		if err != nil {
			return nil, err
		}
		return int8(v[0]), nil

	case TypeUint16:
		v, err := g.read(2)
		if err != nil {
			return nil, err
		}
		return binary.LittleEndian.Uint16(v), nil

	case TypeInt16:
		v, err := g.read(2)
		if err != nil {
			return nil, err
		}
		return int16(binary.LittleEndian.Uint16(v)), nil

	case TypeUint32:
		return g.readUint32()

	case TypeInt32:
		v, err := g.readUint32()
		return int32(v), err

	case TypeFloat32:
		v, err := g.readUint32()
		if err != nil {
			return nil, err
		}
		return math.Float32frombits(v), nil

	case TypeBool:
		v, err := g.read(1)
		if err != nil {
			return nil, err
		}
		if v[0] > 1 {
			return nil, fmt.Errorf("invalid bool value: %d", v[0])
		}
		return v[0] == 1, nil

	case TypeString:
		return g.readString()

	case TypeUint64:
		return g.readUint64()

	case TypeInt64:
		v, err := g.readUint64()
		return int64(v), err

	case TypeFloat64:
		v, err := g.readUint64()
		if err != nil {
			return nil, err
		}
		return math.Float64frombits(v), nil

	case TypeArray:
		elemType, err := g.readUint32()
		if err != nil {
			return nil, err
		}

		if elemType == TypeArray {
			return nil, fmt.Errorf("nested arrays are not supported")
		}

		count, err := g.readUint64()
		if err != nil {
			return nil, err
		}

		if count > uint64(len(g.image)-g.pos) {
			return nil, fmt.Errorf("invalid array count: %d", count)
		}

		values := make([]any, 0, int(count))

		for i := uint64(0); i < count; i++ {
			v, err := g.readValue(elemType)
			if err != nil {
				return nil, err
			}
			values = append(values, v)
		}

		return values, nil
	}

	return nil, fmt.Errorf("unknown metadata type: %d", typ)
}

// --------------------------------------------------
// Tensor data
// --------------------------------------------------

func (g *GGUF) align() error {
	a := g.alignment
	if a == 0 || a&(a-1) != 0 {
		return fmt.Errorf("invalid alignment: %d", a)
	}

	p := uint64(g.pos)
	aligned := (p + a - 1) &^ (a - 1)

	if aligned > uint64(len(g.image)) {
		return fmt.Errorf("alignment exceeds file size")
	}

	g.pos = int(aligned)
	return nil
}

func (g *GGUF) validateTensors() error {
	for _, tensor := range g.Tensors {
		size, err := tensorSize(tensor)
		if err != nil {
			return fmt.Errorf("tensor %q: %w", tensor.Name, err)
		}

		if tensor.Offset > uint64(len(g.image)-g.dataOffset) {
			return fmt.Errorf("tensor %q offset out of bounds", tensor.Name)
		}

		if size > uint64(len(g.image)-g.dataOffset)-tensor.Offset {
			return fmt.Errorf("tensor %q data exceeds file size", tensor.Name)
		}
	}

	return nil
}

// TensorData returns a zero-copy view into mmap.
func (g *GGUF) TensorData(name string) ([]byte, error) {
	for _, tensor := range g.Tensors {
		if tensor.Name != name {
			continue
		}

		size, err := tensorSize(tensor)
		if err != nil {
			return nil, err
		}

		start := uint64(g.dataOffset) + tensor.Offset
		end := start + size

		return g.image[int(start):int(end)], nil
	}

	return nil, fmt.Errorf("tensor not found: %s", name)
}

// --------------------------------------------------
// GGML tensor types
// blockSize, typeSize
// --------------------------------------------------

type tensorType struct {
	blockSize uint64
	typeSize  uint64
}

var tensorTypes = map[uint32]tensorType{
	0:  {1, 4},     // F32
	1:  {1, 2},     // F16
	2:  {32, 18},   // Q4_0
	3:  {32, 20},   // Q4_1
	6:  {32, 22},   // Q5_0
	7:  {32, 24},   // Q5_1
	8:  {32, 34},   // Q8_0
	9:  {32, 40},   // Q8_1
	10: {256, 84},  // Q2_K
	11: {256, 110}, // Q3_K
	12: {256, 144}, // Q4_K
	13: {256, 176}, // Q5_K
	14: {256, 210}, // Q6_K
	15: {256, 292}, // Q8_K
	16: {256, 66},  // IQ2_XXS
	17: {256, 74},  // IQ2_XS
	18: {256, 98},  // IQ3_XXS
	19: {256, 50},  // IQ1_S
	20: {32, 18},   // IQ4_NL
	21: {256, 110}, // IQ3_S
	22: {256, 82},  // IQ2_S
	23: {256, 136}, // IQ4_XS
	24: {1, 1},     // I8
	25: {1, 2},     // I16
	26: {1, 4},     // I32
	27: {1, 8},     // I64
	28: {1, 8},     // F64
	29: {256, 56},  // IQ1_M
	30: {1, 2},     // BF16
}

func tensorSize(t Tensor) (uint64, error) {
	typ, ok := tensorTypes[t.Type]
	if !ok {
		return 0, fmt.Errorf("unsupported tensor type: %d", t.Type)
	}

	if len(t.Dimensions) == 0 {
		return 0, fmt.Errorf("empty tensor dimensions")
	}

	// GGML stores quantized tensors row by row.
	rowElements := t.Dimensions[0]

	if rowElements > math.MaxUint64/typ.typeSize {
		return 0, fmt.Errorf("tensor size overflow")
	}

	rowSize := ((rowElements + typ.blockSize - 1) / typ.blockSize) * typ.typeSize

	rows := uint64(1)

	for _, dim := range t.Dimensions[1:] {
		if dim != 0 && rows > math.MaxUint64/dim {
			return 0, fmt.Errorf("tensor size overflow")
		}
		rows *= dim
	}

	if rowSize > math.MaxUint64/rows {
		return 0, fmt.Errorf("tensor size overflow")
	}

	return rowSize * rows, nil
}

// --------------------------------------------------
// Binary readers
// --------------------------------------------------

func (g *GGUF) read(n int) ([]byte, error) {
	if n < 0 || g.pos < 0 || g.pos > len(g.image)-n {
		return nil, fmt.Errorf("unexpected EOF at offset %d", g.pos)
	}

	b := g.image[g.pos : g.pos+n]
	g.pos += n

	return b, nil
}

func (g *GGUF) readUint32() (uint32, error) {
	b, err := g.read(4)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(b), nil
}

func (g *GGUF) readUint64() (uint64, error) {
	b, err := g.read(8)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(b), nil
}

func (g *GGUF) readString() (string, error) {
	size, err := g.readUint64()
	if err != nil {
		return "", err
	}

	if size > uint64(len(g.image)-g.pos) {
		return "", fmt.Errorf("invalid string size: %d", size)
	}

	b, err := g.read(int(size))
	if err != nil {
		return "", err
	}

	return string(b), nil
}
