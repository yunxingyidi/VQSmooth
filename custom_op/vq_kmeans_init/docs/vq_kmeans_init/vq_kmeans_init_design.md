# VQ KMeans initialization design

One AIV worker owns a group, looping over groups with a block-stride of at most 40 on 910B3. Each owns all center selections, so no atomics or cross-core synchronization is needed. Points use coordinate-major layout [G,2,R]. Read selected coordinates with padded 4-byte GM-to-UB transfers into separate 32-byte scalar slots; store center output in FP32 UB, cast to FP16 after all selections.

For each selected center, stream both input coordinate planes in tiles of 1024 float elements, compute Sub/Adds, Mul, Add, Sqrt in FP32 and Cast to half. Update persistent nearest half distances. Clear the padded weight tail to zero. Cast nearest weights to FP32, ReduceSum for total, and descend a weighted binary tree with aligned ReduceSum operations. Stop at eight weights (32 bytes), and finish by scalar UB reads. This avoids materializing CDF and GM distance intermediates. Uniforms are pre-generated with torch.rand and copied once per group.

UB budget with P=next_power_of_two(max(R,16))<=16384:
- nearest FP16 P*2 <=32768 bytes
- sampling weights FP32 P*4 <=65536 bytes
- reduction scratch FP32 P*4 <=65536 bytes
- x0,x1,delta0,delta1: four 1024-float buffers =16384 bytes
- output centers: 512 float =2048 bytes; half output reuses tile storage after computations
- output indices: 256 int32 =1024 bytes
- uniforms: 256 float =1024 bytes
- scalar coordinates and sum: three 32-byte slots =96 bytes
Total <=184416 bytes, below 192 KiB (196608 bytes). No hidden TQue buffers. Small padded DMA buffers are always >=32 bytes. DataCopyPad has byte lengths and transfers only valid GM bytes; vector compute handles padded UB lanes, never GM tails. No raw UB-to-UB DataCopy.

Events: MTE2_S before scalar reads; MTE2_V before tile computations; V_S after ReduceSum; S_V after scalar UB writes; V_MTE2 before overwriting tile inputs; V_MTE3 before stores; MTE3_V before UB output reuse. PipeBarrier<PIPE_V> orders dependent vector instructions. Every TBuf is initialized before Get, unconditionally on the pure AIV path. Supported casts FP32->FP16, FP16->FP32 only; output indices are scalar UB int32 stores. Scalar loops cover <=8 sampling tail weights, K center outputs, and group control, never full GM tensors.

Output physical group stride uses align_up(K,8) for both center pairs and INT32 indices; return narrow views with logical K. This prevents distinct AIV workers from updating the same 32-byte GM block. Outputs can be noncontiguous when K is not a multiple of eight. P>=16 ensures even the half nearest buffer is at least 32 bytes. All DataCopyPad scalar logical transfers use 4 valid bytes in physical UB buffers >=32 bytes; this is a supported exception to aligned DataCopy minimum lengths.
