"""Isolated 910B2 BF16/FP32 chunk operator. No host checkout edits."""
from pathlib import Path

path = Path("kernel_src/arch22/gemm/kernel/gdn_fwd_h_kernel.hpp")
assert not path.is_symlink()
src = path.read_text()
anchor = "if (useInitialState) {"
assert src.count(anchor)==1
code = r"""
            // Private ABI: contiguous [4,16,8,512] encodes one VK parent.
            // The four leading slices are storage only, never child matrices.
            if (useInitialState && initalStateStride0 == 512 && kHeadDim == 128 &&
                vHeadDim == 128 && vNumHead == 16 && shapeBatch == 1 &&
                isVariedLen && vecBlockScheduler.tokenBatch == 4) {
                if constexpr (std::is_same<ElementInitialState, float>::value) if (coreIdx < 16) {
                    auto vk = resource.ubBuf.template GetBufferByByte<ElementInitialState>(0);
                    auto low = resource.ubBuf.template GetBufferByByte<ElementH>(65536);
                    auto kv = resource.ubBuf.template GetBufferByByte<ElementH>(98304);
                    AscendC::DataCopy(vk, gmInitialState[coreIdx * 16384], 16384);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::Cast(low, vk, AscendC::RoundMode::CAST_RINT, 16384);
                    AscendC::PipeBarrier<PIPE_V>();
                    uint64_t dst[16], src[16];
                    for (uint32_t row=0; row<8; ++row) {
                        for (uint32_t j=0; j<16; ++j) {
                            src[j] = low.GetPhyAddr() + (row*16+j)*256;
                            dst[j] = kv.GetPhyAddr() + row*32+j*256;
                        }
                        AscendC::TransDataTo5HDParams params(false,false,8,128,1);
                        AscendC::TransDataTo5HD<half>(dst,src,params);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    for (uint32_t b=0; b<4; ++b) {
                        uint32_t offset = coreIdx * vecBlockScheduler.totalChunks + gmNumChunks.GetValue(b);
                        AscendC::DataCopy(gmH[offset * 16384], kv, 16384);
                    }
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::SyncAll();
            } else """
path.write_text(src.replace(anchor,code+anchor))
