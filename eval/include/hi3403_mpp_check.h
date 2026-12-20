/*
 * SPDX-License-Identifier: Apache-2.0
 * Clean portable Hi3403V100 / SS928V100 MPP, IVE, VENC/VDEC, VPSS, and ISP
 * compile-check stub header for syntax-verifying Orange Pi Ai Fly C/C++ apps
 * on host/CI machines (macOS clang / Linux gcc) without proprietary SDK binaries.
 * Function signatures match the official Hi3403V100 V5.0 API Reference.
 */
#ifndef HI3403_MPP_CHECK_H_
#define HI3403_MPP_CHECK_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int8_t   td_s8;
typedef uint8_t  td_u8;
typedef int16_t  td_s16;
typedef uint16_t td_u16;
typedef int32_t  td_s32;
typedef uint32_t td_u32;
typedef int64_t  td_s64;
typedef uint64_t td_u64;
typedef float    td_float;
typedef double   td_double;
typedef void     td_void;
typedef uint64_t td_phys_addr_t;
typedef int32_t  td_bool;

#ifndef TD_FALSE
#define TD_FALSE 0
#endif
#ifndef TD_TRUE
#define TD_TRUE 1
#endif
#ifndef TD_SUCCESS
#define TD_SUCCESS 0
#endif
#ifndef TD_NULL
#define TD_NULL ((void *)0)
#endif

/* ---- Common MPP / SYS / Video ---- */
typedef td_s32 ot_vi_pipe;
typedef td_s32 ot_vi_chn;
typedef td_s32 ot_vpss_grp;
typedef td_s32 ot_vpss_chn;
typedef td_s32 ot_venc_chn;
typedef td_s32 ot_vdec_chn;
typedef td_s32 ot_ive_handle;

typedef enum {
    OT_ID_VI = 0,
    OT_ID_VO = 1,
    OT_ID_VPSS = 2,
    OT_ID_VENC = 3,
    OT_ID_VDEC = 4,
    OT_ID_VGS = 5,
    OT_ID_GDC = 6,
    OT_ID_ISP = 7
} ot_mod_id;

typedef struct {
    ot_mod_id mod_id;
    td_s32    dev_id;
    td_s32    chn_id;
} ot_mpp_chn;

typedef enum {
    OT_PT_H264 = 96,
    OT_PT_JPEG = 26,
    OT_PT_MJPEG = 1002,
    OT_PT_H265 = 265
} ot_payload_type;

typedef enum {
    OT_PIXEL_FORMAT_YVU_SEMIPLANAR_420 = 0,
    OT_PIXEL_FORMAT_YUV_SEMIPLANAR_420 = 1,
    OT_PIXEL_FORMAT_RGB_888 = 2,
    OT_PIXEL_FORMAT_BGR_888 = 3
} ot_pixel_format;

typedef struct {
    td_u32 width;
    td_u32 height;
    ot_pixel_format pixel_format;
    td_u32 stride[3];
    td_phys_addr_t phys_addr[3];
    td_void *virt_addr[3];
    td_u64 pts;
    td_u32 time_ref;
} ot_video_frame;

typedef struct {
    ot_video_frame video_frame;
    td_u32 pool_id;
    ot_mod_id mod_id;
} ot_video_frame_info;

td_s32 ss_mpi_sys_init(td_void);
td_s32 ss_mpi_sys_exit(td_void);
td_s32 ss_mpi_sys_bind(const ot_mpp_chn *src_chn, const ot_mpp_chn *dst_chn);
td_s32 ss_mpi_sys_unbind(const ot_mpp_chn *src_chn, const ot_mpp_chn *dst_chn);
td_s32 ss_mpi_sys_mmz_alloc(td_phys_addr_t *phys_addr, td_void **virt_addr,
                            const td_s8 *mmb, const td_s8 *zone, td_u32 len);
td_s32 ss_mpi_sys_mmz_alloc_cached(td_phys_addr_t *phys_addr, td_void **virt_addr,
                                   const td_s8 *mmb, const td_s8 *zone, td_u32 len);
td_s32 ss_mpi_sys_mmz_free(td_phys_addr_t phys_addr, const td_void *virt_addr);
td_s32 ss_mpi_sys_flush_cache(td_phys_addr_t phys_addr, td_void *virt_addr, td_u32 size);

/* ---- VPSS ---- */
td_s32 ss_mpi_vpss_get_chn_frame(ot_vpss_grp grp, ot_vpss_chn chn,
                                 ot_video_frame_info *frame_info, td_s32 milli_sec);
td_s32 ss_mpi_vpss_release_chn_frame(ot_vpss_grp grp, ot_vpss_chn chn,
                                     const ot_video_frame_info *frame_info);

/* ---- IVE (SVP) ---- */
typedef enum {
    OT_SVP_IMG_TYPE_U8C1 = 0,
    OT_SVP_IMG_TYPE_YUV420SP = 2,
    OT_SVP_IMG_TYPE_YUV422SP = 3,
    OT_SVP_IMG_TYPE_U8C3_PACKAGE = 6,
    OT_SVP_IMG_TYPE_U8C3_PLANAR = 7
} ot_svp_img_type;

typedef struct {
    td_u64 phys_addr[3];
    td_u64 virt_addr[3];
    td_u32 stride[3];
    td_u32 width;
    td_u32 height;
    ot_svp_img_type type;
} ot_svp_img;

typedef ot_svp_img ot_svp_src_img;
typedef ot_svp_img ot_svp_dst_img;
typedef ot_svp_img ot_ive_src_img;
typedef ot_svp_img ot_ive_dst_img;

typedef struct {
    td_u64 phys_addr;
    td_u64 virt_addr;
    td_u32 stride;
    td_u32 width;
    td_u32 height;
} ot_svp_data;

typedef ot_svp_data ot_svp_src_data;
typedef ot_svp_data ot_svp_dst_data;

typedef enum {
    OT_IVE_CSC_MODE_VIDEO_BT601_YUV_TO_RGB = 0,
    OT_IVE_CSC_MODE_VIDEO_BT709_YUV_TO_RGB = 1,
    OT_IVE_CSC_MODE_PIC_BT601_YUV_TO_RGB = 2,
    OT_IVE_CSC_MODE_PIC_BT709_YUV_TO_RGB = 3
} ot_ive_csc_mode;

typedef struct {
    ot_ive_csc_mode mode;
} ot_ive_csc_ctrl;

typedef enum {
    OT_IVE_DMA_MODE_DIRECT_COPY = 0,
    OT_IVE_DMA_MODE_INTERVAL_COPY = 1,
    OT_IVE_DMA_MODE_SET_3BYTE = 2,
    OT_IVE_DMA_MODE_SET_8BYTE = 3
} ot_ive_dma_mode;

typedef struct {
    ot_ive_dma_mode mode;
    td_u64 val;
    td_u8 hor_seg_size;
    td_u8 elem_size;
    td_u8 ver_seg_rows;
} ot_ive_dma_ctrl;

typedef enum {
    OT_IVE_THRESH_MODE_BINARY = 0,
    OT_IVE_THRESH_MODE_TRUNC = 1,
    OT_IVE_THRESH_MODE_TO_MIN_VAL = 2
} ot_ive_thresh_mode;

typedef struct {
    ot_ive_thresh_mode mode;
    td_u8 low_threshold;
    td_u8 high_threshold;
    td_u8 min_val;
    td_u8 mid_val;
    td_u8 max_val;
} ot_ive_thresh_ctrl;

typedef struct {
    ot_svp_data mem;
    td_u16 low_threshold;
    td_u16 high_threshold;
    td_s8 mask[25];
} ot_ive_canny_hys_edge_ctrl;

td_s32 ss_mpi_ive_csc(ot_ive_handle *handle, const ot_svp_src_img *src,
                      const ot_svp_dst_img *dst, const ot_ive_csc_ctrl *ctrl, td_bool is_instant);
td_s32 ss_mpi_ive_dma(ot_ive_handle *handle, const ot_svp_data *src,
                      const ot_svp_dst_data *dst, const ot_ive_dma_ctrl *ctrl, td_bool is_instant);
td_s32 ss_mpi_ive_thresh(ot_ive_handle *handle, const ot_svp_src_img *src,
                         const ot_svp_dst_img *dst, const ot_ive_thresh_ctrl *ctrl, td_bool is_instant);
td_s32 ss_mpi_ive_canny_hys_edge(ot_ive_handle *handle, const ot_svp_src_img *src,
                                 const ot_svp_dst_img *edge, const ot_svp_dst_data *stack,
                                 const ot_ive_canny_hys_edge_ctrl *ctrl, td_bool is_instant);
td_s32 ss_mpi_ive_query(ot_ive_handle handle, td_bool *is_finish, td_bool is_block);

/* ---- VENC & VDEC ---- */
typedef enum {
    OT_VENC_RC_MODE_H264_CBR = 1,
    OT_VENC_RC_MODE_H264_VBR = 2,
    OT_VENC_RC_MODE_H265_CBR = 11,
    OT_VENC_RC_MODE_H265_VBR = 12
} ot_venc_rc_mode;

typedef struct {
    ot_payload_type type;
    td_u32 max_pic_width;
    td_u32 max_pic_height;
    td_u32 buf_size;
    td_u32 profile;
    td_bool is_by_frame;
    td_u32 pic_width;
    td_u32 pic_height;
} ot_venc_attr;

typedef struct {
    td_u32 gop;
    td_u32 stats_time;
    td_u32 src_frame_rate;
    td_u32 dst_frame_rate;
    td_u32 bit_rate;
} ot_venc_h265_cbr;

typedef struct {
    ot_venc_rc_mode rc_mode;
    ot_venc_h265_cbr h265_cbr;
    ot_venc_h265_cbr h264_cbr;
} ot_venc_rc_attr;

typedef struct {
    ot_venc_attr venc_attr;
    ot_venc_rc_attr rc_attr;
} ot_venc_chn_attr;

typedef struct {
    td_s32 recv_pic_num;
} ot_venc_start_param;

typedef struct {
    td_phys_addr_t phys_addr;
    td_u8 *addr;
    td_u32 len;
    td_u64 pts;
    td_bool is_frame_end;
    td_u32 offset;
} ot_venc_pack;

typedef struct {
    ot_venc_pack *pack;
    td_u32 pack_cnt;
    td_u32 seq;
} ot_venc_stream;

typedef struct {
    td_u32 cur_packs;
    td_u32 left_pics;
    td_u32 left_stream_bytes;
} ot_venc_chn_status;

typedef struct {
    td_u8 *addr;
    td_u32 len;
    td_u64 pts;
    td_bool end_of_frame;
    td_bool end_of_stream;
    td_bool need_display;
} ot_vdec_stream;

td_s32 ss_mpi_venc_create_chn(ot_venc_chn chn, const ot_venc_chn_attr *attr);
td_s32 ss_mpi_venc_destroy_chn(ot_venc_chn chn);
td_s32 ss_mpi_venc_start_chn(ot_venc_chn chn, const ot_venc_start_param *recv_param);
td_s32 ss_mpi_venc_stop_chn(ot_venc_chn chn);
td_s32 ss_mpi_venc_query_status(ot_venc_chn chn, ot_venc_chn_status *status);
td_s32 ss_mpi_venc_get_stream(ot_venc_chn chn, ot_venc_stream *stream, td_s32 milli_sec);
td_s32 ss_mpi_venc_release_stream(ot_venc_chn chn, ot_venc_stream *stream);
td_s32 ss_mpi_vdec_send_stream(ot_vdec_chn chn, const ot_vdec_stream *stream, td_s32 milli_sec);

/* ---- ISP (3A / AE / AWB / WDR / 3DNR) ---- */
typedef struct {
    td_u32 exp_time;
    td_u32 short_exp_time;
    td_u32 median_exp_time;
    td_u32 long_exp_time;
    td_u32 a_gain;
    td_u32 d_gain;
    td_u32 isp_d_gain;
    td_u32 exposure;
    td_bool exposure_is_max;
    td_s16 hist_error;
    td_u32 iso;
    td_u8 ave_lum;
    td_u32 fps;
} ot_isp_exp_info;

typedef struct {
    td_u16 r_gain;
    td_u16 gr_gain;
    td_u16 gb_gain;
    td_u16 b_gain;
    td_u16 color_temp;
} ot_isp_wb_info;

td_s32 ss_mpi_isp_query_exposure_info(ot_vi_pipe vi_pipe, ot_isp_exp_info *exp_info);
td_s32 ss_mpi_isp_query_wb_info(ot_vi_pipe vi_pipe, ot_isp_wb_info *wb_info);

#ifdef __cplusplus
}
#endif

#endif /* HI3403_MPP_CHECK_H_ */
