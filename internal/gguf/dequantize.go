package gguf

import (
	"encoding/binary"
	"fmt"
	"math"
)

const (
	GGMLTypeF16  uint32 = 1
	GGMLTypeQ4_0 uint32 = 2
	GGMLTypeQ4_1 uint32 = 3
	GGMLTypeQ4_K uint32 = 12
	GGMLTypeQ5_0 uint32 = 6
	GGMLTypeQ5_1 uint32 = 7
	GGMLTypeQ8_0 uint32 = 8
	GGMLTypeBF16 uint32 = 30

	QuantBlockSize = 32
)

// TensorFloat32 decodes a tensor into float32 values.
// The returned slice is newly allocated.
func (g *GGUF) TensorFloat32(name string) ([]float32, error) {
	var tensor *Tensor

	for i := range g.Tensors {
		if g.Tensors[i].Name == name {
			tensor = &g.Tensors[i]
			break
		}
	}

	if tensor == nil {
		return nil, fmt.Errorf("tensor not found: %s", name)
	}

	data, err := g.TensorData(name)
	if err != nil {
		return nil, err
	}

	count := uint64(1)
	for _, dim := range tensor.Dimensions {
		if dim == 0 || count > uint64(MaxInt())/dim {
			return nil, fmt.Errorf("invalid tensor dimensions")
		}
		count *= dim
	}

	switch tensor.Type {
	case GGMLTypeF16:
		return decodeF16(data, count)

	case GGMLTypeBF16:
		return decodeBF16(data, count)

	case GGMLTypeQ4_0:
		return decodeQ4_0(data, count)

	case GGMLTypeQ4_1:
		return decodeQ4_1(data, count)

	case GGMLTypeQ5_0:
		return decodeQ5_0(data, count)

	case GGMLTypeQ5_1:
		return decodeQ5_1(data, count)

	case GGMLTypeQ8_0:
		return decodeQ8_0(data, count)

	case GGMLTypeQ4_K:
		return DecodeQ4_K(data, count)

	default:
		return nil, fmt.Errorf(
			"unsupported tensor type for float32 decoding: %d",
			tensor.Type,
		)
	}
}

// --------------------------------------------------
// F16
// --------------------------------------------------

func decodeF16(data []byte, count uint64) ([]float32, error) {
	if uint64(len(data)) != count*2 {
		return nil, fmt.Errorf("invalid F16 data size")
	}

	result := make([]float32, int(count))

	for i := range result {
		v := binary.LittleEndian.Uint16(data[i*2:])
		result[i] = HalfToFloat32(v)
	}

	return result, nil
}

func HalfToFloat32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := int((h >> 10) & 0x1f)
	mant := uint32(h & 0x03ff)

	var bits uint32

	switch exp {
	case 0:
		if mant == 0 {
			bits = sign
		} else {
			e := -14

			for mant&0x400 == 0 {
				mant <<= 1
				e--
			}

			mant &= 0x3ff

			bits = sign |
				uint32(e+127)<<23 |
				mant<<13
		}

	case 31:
		bits = sign | 0x7f800000 | mant<<13

	default:
		bits = sign |
			uint32(exp-15+127)<<23 |
			mant<<13
	}

	return math.Float32frombits(bits)
}

// --------------------------------------------------
// BF16
// --------------------------------------------------

func decodeBF16(data []byte, count uint64) ([]float32, error) {
	if uint64(len(data)) != count*2 {
		return nil, fmt.Errorf("invalid BF16 data size")
	}

	result := make([]float32, int(count))

	for i := range result {
		v := binary.LittleEndian.Uint16(data[i*2:])
		result[i] = math.Float32frombits(uint32(v) << 16)
	}

	return result, nil
}

// --------------------------------------------------
// Q4_0
// block_q4_0:
//   fp16 d
//   uint8 qs[16]
//
// x[i]      = d * (qs[i] & 0x0F - 8)
// x[i + 16] = d * (qs[i] >> 4 - 8)
// --------------------------------------------------

func decodeQ4_0(data []byte, count uint64) ([]float32, error) {
	const blockBytes = 18

	return decodeBlocks(data, count, blockBytes,
		func(block []byte, dst []float32) {
			d := HalfToFloat32(
				binary.LittleEndian.Uint16(block[:2]),
			)

			for i := 0; i < 16; i++ {
				q := block[2+i]

				dst[i] = d * (float32(q&0x0f) - 8)
				dst[i+16] = d * (float32(q>>4) - 8)
			}
		},
	)
}

// --------------------------------------------------
// Q4_1
// block_q4_1:
//   fp16 d
//   fp16 m
//   uint8 qs[16]
//
// x = d * q + m
// --------------------------------------------------

func decodeQ4_1(data []byte, count uint64) ([]float32, error) {
	const blockBytes = 20

	return decodeBlocks(data, count, blockBytes,
		func(block []byte, dst []float32) {
			d := HalfToFloat32(
				binary.LittleEndian.Uint16(block[:2]),
			)

			m := HalfToFloat32(
				binary.LittleEndian.Uint16(block[2:4]),
			)

			for i := 0; i < 16; i++ {
				q := block[4+i]

				dst[i] = d*float32(q&0x0f) + m
				dst[i+16] = d*float32(q>>4) + m
			}
		},
	)
}

// --------------------------------------------------
// Q5_0
// block_q5_0:
//   fp16 d
//   uint8 qh[4]
//   uint8 qs[16]
//
// x = d * (q - 16)
// --------------------------------------------------

func decodeQ5_0(data []byte, count uint64) ([]float32, error) {
	const blockBytes = 22

	return decodeBlocks(data, count, blockBytes,
		func(block []byte, dst []float32) {
			d := HalfToFloat32(
				binary.LittleEndian.Uint16(block[:2]),
			)

			qh := binary.LittleEndian.Uint32(block[2:6])

			for i := 0; i < 16; i++ {
				q := block[6+i]

				lo := uint32(q & 0x0f)
				hi := uint32(q >> 4)

				lo |= ((qh >> uint(i)) & 1) << 4
				hi |= ((qh >> uint(i+16)) & 1) << 4

				dst[i] = d * (float32(lo) - 16)
				dst[i+16] = d * (float32(hi) - 16)
			}
		},
	)
}

// --------------------------------------------------
// Q5_1
// block_q5_1:
//   fp16 d
//   fp16 m
//   uint8 qh[4]
//   uint8 qs[16]
//
// x = d * q + m
// --------------------------------------------------

func decodeQ5_1(data []byte, count uint64) ([]float32, error) {
	const blockBytes = 24

	return decodeBlocks(data, count, blockBytes,
		func(block []byte, dst []float32) {
			d := HalfToFloat32(
				binary.LittleEndian.Uint16(block[:2]),
			)

			m := HalfToFloat32(
				binary.LittleEndian.Uint16(block[2:4]),
			)

			qh := binary.LittleEndian.Uint32(block[4:8])

			for i := 0; i < 16; i++ {
				q := block[8+i]

				lo := uint32(q & 0x0f)
				hi := uint32(q >> 4)

				lo |= ((qh >> uint(i)) & 1) << 4
				hi |= ((qh >> uint(i+16)) & 1) << 4

				dst[i] = d*float32(lo) + m
				dst[i+16] = d*float32(hi) + m
			}
		},
	)
}

// --------------------------------------------------
// Q8_0
// block_q8_0:
//   fp16 d
//   int8 qs[32]
//
// x = d * qs
// --------------------------------------------------

func decodeQ8_0(data []byte, count uint64) ([]float32, error) {
	const blockBytes = 34

	return decodeBlocks(data, count, blockBytes,
		func(block []byte, dst []float32) {
			d := HalfToFloat32(
				binary.LittleEndian.Uint16(block[:2]),
			)

			for i := 0; i < 32; i++ {
				q := int8(block[2+i])
				dst[i] = d * float32(q)
			}
		},
	)
}

// --------------------------------------------------
// Common block decoder
// --------------------------------------------------

func decodeBlocks(
	data []byte,
	count uint64,
	blockBytes int,
	decode func(block []byte, dst []float32),
) ([]float32, error) {
	if count == 0 || count > uint64(MaxInt()) {
		return nil, fmt.Errorf("invalid element count: %d", count)
	}

	if count%QuantBlockSize != 0 {
		return nil, fmt.Errorf(
			"element count %d is not divisible by %d",
			count,
			QuantBlockSize,
		)
	}

	blocks := count / QuantBlockSize

	if blocks > uint64(MaxInt()/blockBytes) {
		return nil, fmt.Errorf("tensor data size overflow")
	}

	expected := blocks * uint64(blockBytes)

	if uint64(len(data)) != expected {
		return nil, fmt.Errorf(
			"invalid block data size: got %d, expected %d",
			len(data),
			expected,
		)
	}

	result := make([]float32, int(count))

	for i := uint64(0); i < blocks; i++ {
		offset := int(i) * blockBytes
		dstOffset := int(i) * QuantBlockSize

		decode(
			data[offset:offset+blockBytes],
			result[dstOffset:dstOffset+QuantBlockSize],
		)
	}

	return result, nil
}

func DecodeQ4_K(data []byte, count uint64) ([]float32, error) {
	const (
		blockSize  = 256
		blockBytes = 144
	)

	if count == 0 || count%blockSize != 0 {
		return nil, fmt.Errorf("invalid Q4_K element count: %d", count)
	}

	blocks := count / blockSize

	if blocks > uint64(MaxInt()/blockBytes) {
		return nil, fmt.Errorf("Q4_K size overflow")
	}

	if uint64(len(data)) != blocks*blockBytes {
		return nil, fmt.Errorf("invalid Q4_K data size")
	}

	result := make([]float32, int(count))

	for b := uint64(0); b < blocks; b++ {
		block := data[int(b)*blockBytes:]
		dst := result[int(b)*blockSize:]

		d := HalfToFloat32(binary.LittleEndian.Uint16(block[0:2]))
		dmin := HalfToFloat32(binary.LittleEndian.Uint16(block[2:4]))

		scales := block[4:16]
		qs := block[16:144]

		is := 0

		for j := 0; j < 256; j += 64 {
			for l := 0; l < 2; l++ {
				sc := is
				{
					var scale, min uint8

					if sc < 4 {
						scale = scales[sc] & 0x3f
						min = scales[sc+4] & 0x3f
					} else {
						scale = (scales[sc+4] & 0x0f) |
							((scales[sc-4] >> 6) << 4)

						min = (scales[sc+4] >> 4) |
							((scales[sc] >> 6) << 4)
					}

					d1 := d * float32(scale)
					m1 := dmin * float32(min)

					for k := 0; k < 32; k++ {
						q := qs[j/2+k]

						var v uint8
						if l == 0 {
							v = q & 0x0f
						} else {
							v = q >> 4
						}

						dst[j+l*32+k] =
							d1*float32(v) - m1
					}
				}

				is++
			}
		}
	}

	return result, nil
}
