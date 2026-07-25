#!/usr/bin/env Rscript
# =============================================================================
# Figure 1 - study overview (schematic). Portrait rebuild matching the user's
# reference design, with: browser-style task panel; ENRICHED model pipeline
# (tensor shapes on arrows + residual-block internal detail + receptive field);
# evaluation with the REAL fold->chromosome partition + fold ideogram; analysis
# roadmap with mini-thumbnails. Reproducible R/ggplot2, Arial embedded via
# cairo_pdf (clean subset -> no garbled glyphs); explicit coords -> no occlusion.
# Verified facts (src/deepis_direct, clean_outer_cv/job_manifest.tsv, summary.json):
#   6 epigenomic inputs (ATAC-seq, CTCF, H3K4me1, H3K4me3, H3K27ac, RAD21);
#   input 6 x 1400 (+/-700 kb, 1 kb bins); target 10 kb IS (log2);
#   1-D dilated residual CNN, 583,681 params; 22 autosomes -> 5 disjoint folds;
#   3 seeds {42,13,99}; 60 checkpoints. See reports/fig1_information_spec.md.
# Output: figures/main_v3_R/Fig1.{pdf,png}
# =============================================================================
EPIINSULA_ROOT <- Sys.getenv("EPIINSULA_ROOT", unset = normalizePath("."))
source(file.path(EPIINSULA_ROOT, "scripts/deepis_direct/figures_v3_R/figure_theme.R"))
suppressMessages({ library(scales); library(textshaping) })
set.seed(7)
FAM <- "Arial"; PT2MM <- 25.4/72
W <- 180; H <- 252
PT <- function(pt) pt/.pt

# ---- palette ----------------------------------------------------------------
INK <- "#1B2733"; INK70 <- "#44515E"; GREY <- "#6E767D"
FRAME <- "#D2DCE6"; HAIR <- "#E4E6E9"
NAVY <- "#245A8D"; NAVY_DK <- "#173B5E"; BOXFILL <- "#EAF1F8"
GREENB <- "#3E8E6E"; GREENF <- "#E9F4EE"; GREYF <- "#EEF1F4"; GREYB <- "#8B95A0"
BADGE <- "#EEF3F8"; ARROW <- "#2B2B2B"
ROSE <- "#D1495B"; ROSE_DK <- "#9E2F3D"; TRAIN <- "#E6EDF5"; TRAIN_B <- "#B9C8D8"
TRK_ORDER <- c("ATAC-seq","CTCF","RAD21","H3K4me1","H3K4me3","H3K27ac")
# canonical TRACK_COLS (figure_theme.R) so track hues match the real browser tracks
TRKCOL <- c("ATAC-seq"="#2E86AB","CTCF"="#D1495B","RAD21"="#33628E",
            "H3K4me1"="#4C9F70","H3K4me3"="#E1A730","H3K27ac"="#7A6FAD")
FOLDCOL <- c("#2E86AB","#E1A730","#4C9F70","#D1495B","#8E6FB0")
STAGE <- c("#245A8D","#E1A730","#8E6FB0","#4C9F70","#D1495B")

# ---- accumulators + helpers -------------------------------------------------
RECTS<-list(); SEGA<-list(); SEGL<-list(); TXTS<-list(); POLYS<-list(); PATHS<-list(); PTS<-list(); .gid<-0L
addrect <- function(x0,x1,y0,y1,fill,colour=NA,lw=0.9,lty="solid")
  RECTS[[length(RECTS)+1L]]<<-data.frame(xmin=x0*W,xmax=x1*W,ymin=y0*H,ymax=y1*H,
    fill=fill,colour=ifelse(is.na(colour),NA,colour),lw=lw,lty=lty,stringsAsFactors=FALSE)
rrect <- function(x0,x1,y0,y1,r_mm=2,nseg=10){ rx<-min(r_mm/W,(x1-x0)/2); ry<-min(r_mm/H,(y1-y0)/2)
  a<-function(cx,cy,t0,t1){t<-seq(t0,t1,length.out=nseg);data.frame(x=cx+rx*cos(t),y=cy+ry*sin(t))}
  rbind(a(x0+rx,y0+ry,pi,1.5*pi),a(x1-rx,y0+ry,1.5*pi,2*pi),a(x1-rx,y1-ry,0,.5*pi),a(x0+rx,y1-ry,.5*pi,pi)) }
addroundrect <- function(x0,x1,y0,y1,fill,colour=NA,lw=1.0,r_mm=2){ d<-rrect(x0,x1,y0,y1,r_mm); .gid<<-.gid+1L
  POLYS[[length(POLYS)+1L]]<<-data.frame(x=d$x*W,y=d$y*H,grp=.gid,fill=fill,colour=ifelse(is.na(colour),NA,colour),lw=lw,stringsAsFactors=FALSE) }
addtext <- function(x,y,label,pt,colour=INK,hjust=0,vjust=0.5,face="plain",angle=0,lh=1.12,force_black=TRUE){
  # text is pure black, EXCEPT the white badge word and the coloured bigWig track names (force_black=FALSE)
  colour <- if (identical(colour,"white")) "white" else if (isFALSE(force_black)) colour else "#000000"
  TXTS[[length(TXTS)+1L]]<<-data.frame(x=x*W,y=y*H,label=label,size=PT(pt),colour=colour,hjust=hjust,vjust=vjust,face=face,angle=angle,lh=lh,stringsAsFactors=FALSE) }
addseg <- function(x0,y0,x1,y1,colour=INK,lw=1.0,arrow=FALSE,lty="solid",alpha=1){
  d<-data.frame(x=x0*W,y=y0*H,xend=x1*W,yend=y1*H,colour=scales::alpha(colour,alpha),lw=lw,lty=lty,stringsAsFactors=FALSE)
  if(arrow) SEGA[[length(SEGA)+1L]]<<-d else SEGL[[length(SEGL)+1L]]<<-d }
addpoly <- function(xc,yc,fill,colour=NA,lw=0.4,alpha=1){ .gid<<-.gid+1L
  POLYS[[length(POLYS)+1L]]<<-data.frame(x=xc,y=yc,grp=.gid,fill=scales::alpha(fill,alpha),colour=ifelse(is.na(colour),NA,colour),lw=lw,stringsAsFactors=FALSE) }
addpath <- function(xc,yc,colour,lw=1.0,lty="solid"){ .gid<<-.gid+1L
  PATHS[[length(PATHS)+1L]]<<-data.frame(x=xc,y=yc,grp=.gid,colour=colour,lw=lw,lty=lty,stringsAsFactors=FALSE) }
addpt <- function(xc,yc,shape,fill,colour,size)
  PTS[[length(PTS)+1L]]<<-data.frame(x=xc,y=yc,shape=shape,fill=fill,colour=colour,size=size,stringsAsFactors=FALSE)
gpeak <- function(x,c,a,w){s<-numeric(length(x));for(i in seq_along(c)) s<-s+a[i]*exp(-0.5*((x-c[i])/w[i])^2);s}
addlabel_r <- function(x_right,y,label,pt,colour,face="plain"){ wt<-if(identical(face,"bold"))"bold" else "normal"
  sh<-textshaping::shape_text(label,family=FAM,size=pt,weight=wt); g<-sh$shape; chars<-strsplit(label,"")[[1]]
  if(nrow(g)!=length(chars)){addtext(x_right,y,label,pt,colour=colour,hjust=1,face=face,force_black=FALSE);return(invisible())}
  x0<-x_right*W-sh$metrics$width*PT2MM
  for(k in seq_along(chars)){ if(chars[k]==" ")next; addtext((x0+g$x_offset[k]*PT2MM)/W,y,chars[k],pt,colour=colour,hjust=0,vjust=0.5,face=face,force_black=FALSE) } }
frame <- function(x0,x1,y0,y1) addroundrect(x0,x1,y0,y1,fill="white",colour=FRAME,lw=0.5,r_mm=2.4)
ptag  <- function(x,y,letter,title){ addtext(x,y,letter,10.5,colour=INK,hjust=0,vjust=1,face="bold") }

T_TITLE<-8.3; T_H<-6.6; T_BODY<-6.1; T_SMALL<-5.8; T_TINY<-5.4
Bn <- c(0.135,0.300,0.485,0.630,0.815); Bs <- c(1.0,0.72,1.0,0.62,0.86)
Dc <- c(0.067,0.217,0.392,0.557,0.722,0.907)

# =============================================================================
# PANEL A  — browser (contained within frame; x-axis inside)
# =============================================================================
ptag(0.020, 0.992, "A", "Task: epigenomic tracks predict TAD-boundary insulation")
frame(0.020, 0.980, 0.660, 0.974)
xL<-0.075; xR<-0.760
mx <- function(u)(xL+u*(xR-xL))*W
addtext(0.965, 0.962, "input window ±700 kb  =  1400 bins × 1 kb  ·  6 tracks", T_SMALL, colour=INK70, hjust=1, vjust=1, face="bold")
# Hi-C triangle
N<-140; bpos<-round(Bn*N); cuts<-c(0,bpos,N); dom<-findInterval(0:(N-1),cuts); ytop<-N*0.30
gr<-expand.grid(i=0:(N-1),j=0:(N-1)); gr<-subset(gr,j>=i & (j-i)/2<=ytop)
dd<-gr$j-gr$i; same<-dom[gr$i+1]==dom[gr$j+1]
val<-exp(-dd/30)*ifelse(same,1.0,0.34); t01<-((val-min(val))/(max(val)-min(val)))^0.72; t01<-0.92*t01
pal<-colorRampPalette(c("#FFF7EC","#FEE8C8","#FDD49E","#FDBB84","#FC8D59","#EF6548","#D7301F","#B01A18"))(256)
fillc<-pal[1+round(255*t01)]
hyA0<-0.860; hhA<-0.093; myP<-function(yd)(hyA0+(yd/ytop)*hhA)*H
ii<-gr$i; jj<-gr$j
X<-as.vector(rbind((ii+jj)/2,(ii+jj+1)/2,(ii+jj+2)/2,(ii+jj+1)/2)); Y<-pmax(as.vector(rbind((jj-ii)/2,(jj-ii-1)/2,(jj-ii)/2,(jj-ii+1)/2)),0)
n<-nrow(gr); POLYS[[length(POLYS)+1L]]<-data.frame(x=mx(X/N),y=myP(Y),grp=.gid+rep(seq_len(n),each=4),fill=rep(fillc,each=4),colour=NA,lw=0,stringsAsFactors=FALSE); .gid<-.gid+n
addtext(0.775, hyA0+0.55*hhA, "Hi-C contact map", T_BODY, colour=INK, hjust=0, vjust=0.5)
# insulation curve
iyA0<-0.820; ihA<-0.032; xb<-seq(0,1,length.out=500); IS<-rep(0,length(xb)); for(k in seq_along(Bn)) IS<-IS-Bs[k]*exp(-0.5*((xb-Bn[k])/0.020)^2)
IS<-(IS-mean(IS))/sd(IS); d0<-min(IS)-0.35; d1<-max(IS)+0.55; myI<-function(v)(iyA0+(v-d0)/(d1-d0)*ihA)*H
topline<-(iyA0+ihA)
addpoly(c(mx(xb),rev(mx(xb))), c(myI(IS), rep(topline*H,length(xb))), fill="#9AA3AB", alpha=0.28)
addpath(mx(xb), myI(IS), colour="#2B2B2B", lw=0.75)
addtext(0.775, iyA0+ihA/2, "Insulation score", T_BODY, colour=INK, hjust=0, vjust=0.5)
# six tracks
xx<-seq(0,1,length.out=720); tyT<-0.802; lh<-0.0122; gp<-0.0036
spec<-list(
 "ATAC-seq"=list(c(Dc,Bn),c(rep(0.9,6),0.45*Bs),c(rep(0.011,6),rep(0.006,5))),
 "CTCF"=list(Bn,1.0*Bs,rep(0.0052,5)),"RAD21"=list(Bn,0.92*Bs,rep(0.006,5)),
 "H3K4me1"=list(Dc,c(0.65,0.9,0.55,0.85,0.7,0.6),rep(0.024,6)),
 "H3K4me3"=list(Dc,c(0.95,0.5,0.9,0.45,0.85,0.55),rep(0.0075,6)),
 "H3K27ac"=list(Dc,c(0.85,0.75,0.9,0.6,0.95,0.65),rep(0.015,6)))
for(i in seq_along(TRK_ORDER)){ nm<-TRK_ORDER[i]; sp<-spec[[nm]]; top<-tyT-(i-1)*(lh+gp); yb<-top-lh
  sig<-gpeak(xx,sp[[1]],sp[[2]],sp[[3]]); sig<-sig/max(sig); xc<-mx(xx); yc<-(yb+sig*lh*0.9)*H
  addpoly(c(xc,rev(xc)),c(yc,rep(yb*H,length(xc))),fill=TRKCOL[[nm]],alpha=0.42)
  addpath(xc,yc,colour=TRKCOL[[nm]],lw=0.4); addseg(xL,yb,xR,yb,colour=HAIR,lw=0.3)
  addtext(0.775, yb+lh/2, nm, T_BODY, colour=TRKCOL[[nm]], hjust=0, vjust=0.5, face="bold", force_black=FALSE) }
trk_bot<-tyT-5*(lh+gp)-lh
for(k in seq_along(Bn)) addseg(mx(Bn[k])/W, trk_bot-0.003, mx(Bn[k])/W, hyA0+0.02, colour=TRKCOL[["CTCF"]], lw=0.35, lty="22", alpha=0.20)
axy<-trk_bot-0.011; addseg(xL,axy,xR,axy,colour=INK70,lw=0.5)
for(tk in seq(0,1,0.25)){ addseg(xL+tk*(xR-xL),axy,xL+tk*(xR-xL),axy-0.004,colour=INK70,lw=0.5)
  addtext(xL+tk*(xR-xL),axy-0.010,c("-700","-350","0","350","700")[round(tk*4)+1],T_SMALL,colour=INK70,hjust=0.5,vjust=1) }
addtext((xL+xR)/2, axy-0.022, "kb from window center", T_SMALL, colour=INK70, hjust=0.5, vjust=1)

# =============================================================================
# PANEL B  — ENRICHED model pipeline (boxes + tensor shapes + residual detail)
# =============================================================================
ptag(0.020, 0.650, "B", "Model: 1-D dilated residual CNN")
frame(0.020, 0.980, 0.438, 0.636)
bx<-c(0.035,0.192,0.349,0.506,0.663,0.820); bw<-0.140; by0<-0.556; by1<-0.622
titles<-c("INPUT","CONV STEM","RESIDUAL TOWER","READOUT","MLP HEAD","OUTPUT")
for(i in 1:6){ x0<-bx[i]; x1<-x0+bw; isout<-i==6; isin<-i==1
  fillc2<-if(isout) GREENF else if(isin) GREYF else BOXFILL; bc<-if(isout) GREENB else if(isin) GREYB else NAVY
  addroundrect(x0,x1,by0,by1,fill=fillc2,colour=bc,lw=0.65,r_mm=1.6)
  addtext(x0+0.010, by1-0.011, titles[i], T_SMALL, colour=if(isout) GREENB else INK70, hjust=0, vjust=0.5, face="bold")
  addseg(x0+0.010, by1-0.020, x1-0.010, by1-0.020, colour=HAIR, lw=0.4) }
addtext(bx[1]+0.010, by0+0.044, "6 × 1400", T_H, colour=INK, hjust=0, vjust=0.5, face="bold")
addtext(bx[1]+0.010, by0+0.028, "1400 bins × 1 kb", T_TINY, colour=INK70, hjust=0, vjust=0.5)
addtext(bx[1]+0.010, by0+0.016, "±700 kb window", T_TINY, colour=INK70, hjust=0, vjust=0.5)
addtext(bx[2]+0.010, by0+0.044, "6 → 128", T_H, colour=INK, hjust=0, vjust=0.5, face="bold")
addtext(bx[2]+0.010, by0+0.028, "kernel 7", T_TINY, colour=INK70, hjust=0, vjust=0.5)
addtext(bx[2]+0.010, by0+0.016, "BatchNorm, GELU", T_TINY, colour=INK70, hjust=0, vjust=0.5)
addtext(bx[3]+0.010, by0+0.044, "8 blocks", T_H, colour=INK, hjust=0, vjust=0.5, face="bold")
addtext(bx[3]+0.010, by0+0.028, "kernel 3, width 128", T_TINY, colour=INK70, hjust=0, vjust=0.5)
nb<-8; sw<-(bw-0.020-0.002*(nb-1))/nb; shd<-colorRampPalette(c("#DCE9F5",NAVY))(nb)
for(j in 1:nb){ xb0<-bx[3]+0.010+(j-1)*(sw+0.002); addrect(xb0,xb0+sw,by0+0.006,by0+0.017,fill=shd[j],colour=scales::alpha(NAVY_DK,0.5),lw=0.3) }
addtext(bx[4]+0.010, by0+0.044, "2 × 128", T_H, colour=INK, hjust=0, vjust=0.5, face="bold")
addtext(bx[4]+0.010, by0+0.028, "center bin +", T_TINY, colour=INK70, hjust=0, vjust=0.5)
addtext(bx[4]+0.010, by0+0.016, "global mean", T_TINY, colour=INK70, hjust=0, vjust=0.5)
addtext(bx[5]+0.010, by0+0.044, "256 → 192 → 1", T_H, colour=INK, hjust=0, vjust=0.5, face="bold")
addtext(bx[5]+0.010, by0+0.028, "GELU", T_TINY, colour=INK70, hjust=0, vjust=0.5)
addtext(bx[5]+0.010, by0+0.016, "dropout 0.3", T_TINY, colour=INK70, hjust=0, vjust=0.5)
addtext(bx[6]+0.010, by0+0.044, "insulation", T_H, colour=GREENB, hjust=0, vjust=0.5, face="bold")
addtext(bx[6]+0.010, by0+0.028, "center 10 kb bin", T_TINY, colour=INK70, hjust=0, vjust=0.5)
addtext(bx[6]+0.010, by0+0.016, "scalar", T_TINY, colour=INK70, hjust=0, vjust=0.5)
# tensor shapes carried between boxes (output of each stage)
tsh<-c("6×1400","128×1400","128×1400","256","1")
for(i in 1:5){ xa<-bx[i]+bw+0.002; xe<-bx[i+1]-0.002; addseg(xa,(by0+by1)/2,xe,(by0+by1)/2,colour=ARROW,lw=0.75,arrow=TRUE)
  addtext((xa+xe)/2,0.630,tsh[i],4.5,colour=GREY,hjust=0.5,vjust=0.5) }
# residual-block internal detail (enrichment), dashed leader from RESIDUAL TOWER
addseg(bx[3]+bw/2, by0-0.001, bx[3]+bw/2, 0.526, colour=NAVY, lw=0.5, lty="22", alpha=0.6)
rcx0<-0.250; rcx1<-0.760; rcy0<-0.484; rcy1<-0.526
addroundrect(rcx0,rcx1,rcy0,rcy1,fill="#F6F9FC",colour=FRAME,lw=0.5,r_mm=1.2)
addtext(rcx0+0.010, 0.519, "residual block ×8", T_TINY, colour=NAVY, hjust=0, vjust=0.5, face="bold")
addtext(rcx0+0.010, 0.495, "dilation 1→128", 4.6, colour=GREY, hjust=0, vjust=0.5)
sbtop<-0.510; sbbot<-0.491
# EXACT block order from model.py DilatedResidualBlock.forward: BN -> dilated conv -> GELU -> 1x1 conv -> dropout -> (+x)
sub<-c("BN","dilated\nconv","GELU","1×1\nconv","drop"); sbw<-0.070; sbx<-0.362
for(j in seq_along(sub)){ x0<-sbx+(j-1)*(sbw+0.014); addroundrect(x0,x0+sbw,sbbot,sbtop,fill="white",colour=NAVY,lw=0.5,r_mm=0.8)
  addtext(x0+sbw/2,(sbbot+sbtop)/2,sub[j],4.7,colour=INK70,hjust=0.5,vjust=0.5,lh=1.0)
  if(j<length(sub)) addseg(x0+sbw+0.001,(sbbot+sbtop)/2,x0+sbw+0.013,(sbbot+sbtop)/2,colour=ARROW,lw=0.7,arrow=TRUE) }
# skip arc + plus (entirely inside the callout: baseline above sub-boxes, apex below box top)
arcx<-seq(sbx-0.004, sbx+4*(sbw+0.014)-0.010, length.out=40); arcy<-0.513+0.007*sin(pi*(arcx-min(arcx))/(max(arcx)-min(arcx)))
addpath(arcx*W, arcy*H, colour=ROSE, lw=0.6); addtext(sbx+4*(sbw+0.014)-0.006, 0.520, "+", T_SMALL, colour=ROSE, hjust=0.5, vjust=0.5, face="bold")
# footer badge
addroundrect(0.035, 0.965, 0.448, 0.478, fill=BADGE, colour=FRAME, lw=0.6, r_mm=1.4)
addroundrect(0.042, 0.128, 0.451, 0.475, fill=NAVY, colour=NA, r_mm=1.2)
addtext(0.085, 0.463, "EpiInsula", T_BODY, colour="white", hjust=0.5, vjust=0.5, face="bold")
addtext(0.140, 0.463, "583,681 trainable parameters  ·  one model per cell line  ·  H1-hESC · GM12878 · IMR-90 · K562", T_SMALL, colour=INK, hjust=0, vjust=0.5, face="bold")

# =============================================================================
# PANEL C  — evaluation (filled: grid + chrom lists + fold ideogram + leakage)
# =============================================================================
ptag(0.020, 0.424, "C", "Evaluation: chromosome-disjoint 5-fold OOF")
frame(0.020, 0.610, 0.020, 0.410)
# (1) Leave-one-fold-out grid — enlarged, self-labelled cells (no separate legend)
addtext(0.040, 0.406, "Leave-one-fold-out", T_H, colour=INK, hjust=0, vjust=1, face="bold")
gx0<-0.118; gyt<-0.358; cw<-0.036; ch<-0.028; gg<-0.009
for(r in 0:4){ addtext(gx0-0.009, gyt-r*(ch+gg)+ch/2, paste0("fold ",r+1), T_TINY, colour=INK70, hjust=1, vjust=0.5)
  for(c in 0:4){ xc<-gx0+c*(cw+gg); yr<-gyt-r*(ch+gg); held<-(c==r)
    addroundrect(xc,xc+cw,yr,yr+ch,fill=if(held) ROSE else TRAIN, colour=if(held) ROSE_DK else TRAIN_B, lw=0.55, r_mm=0.9)
    addtext(xc+cw/2,yr+ch/2, if(held)"test" else "train", 4.7, colour=if(held)"white" else INK70, hjust=0.5, vjust=0.5, face=if(held)"bold" else "plain") } }
# (2) Real test chromosomes (data; pairs with the numbered ideogram)
addtext(0.360, 0.406, "Real test chromosomes", T_H, colour=INK, hjust=0, vjust=1, face="bold")
folds_chr<-c("chr 1, 11, 15, 20, 21","chr 2, 9, 14, 19, 22","chr 3, 8, 10, 17","chr 4, 7, 12, 18","chr 5, 6, 13, 16")
for(f in 1:5){ yy<-0.360-(f-1)*0.028
  addrect(0.360,0.376,yy,yy+0.015,fill=FOLDCOL[f],colour=NA)
  addtext(0.384,yy+0.0075,paste0("fold ",f),T_SMALL,colour=INK70,hjust=0,vjust=0.5,face="bold")
  addtext(0.440,yy+0.0075,folds_chr[f],T_SMALL,colour=INK,hjust=0,vjust=0.5) }
# (3) numbered chromosome ideogram — enlarged (REAL fold membership)
addtext(0.040, 0.204, "All 22 autosomes, coloured by fold", T_SMALL, colour=INK70, hjust=0, vjust=1, face="bold")
fold_of<-c(0,1,2,3,4,4,3,2,1,2,0,3,4,1,0,4,2,3,1,0,0,1)
ibx0<-0.045; ibx1<-0.590; iyb<-0.164; ihb<-0.026; gapf<-0.0024
bw22<-((ibx1-ibx0)-gapf*21)/22
for(i in 1:22){ x0<-ibx0+(i-1)*(bw22+gapf)
  addroundrect(x0,x0+bw22,iyb,iyb+ihb,fill=FOLDCOL[fold_of[i]+1],colour="white",lw=0.4,r_mm=0.6)
  addtext(x0+bw22/2, iyb+ihb/2, as.character(i), 5.6, colour="white", hjust=0.5, vjust=0.5, face="bold") }
# (4) Concrete leakage diagram: a test bin's +/-700 kb input window stays inside the held-out fold
addseg(0.040,0.140,0.590,0.140,colour=HAIR,lw=0.5)
addtext(0.040, 0.132, "Leakage control", T_BODY, colour=INK, hjust=0, vjust=1, face="bold")
trky<-0.106; trkh<-0.013
addrect(0.070,0.300,trky,trky+trkh,fill="#D7E6F4",colour="#9FBAD6",lw=0.4)          # train-fold chromosome(s)
addrect(0.315,0.560,trky,trky+trkh,fill="#F5D3D8",colour="#DDA6AE",lw=0.4)          # test-fold chromosome(s), held out
addseg(0.3075,trky-0.007,0.3075,trky+trkh+0.014,colour=INK,lw=0.7,lty="22")         # fold boundary
addtext(0.185, trky+trkh+0.008, "train fold", T_TINY, colour=INK, hjust=0.5, vjust=0.5)
addtext(0.470, trky+trkh+0.008, "test fold (held out)", T_TINY, colour=INK, hjust=0.5, vjust=0.5)
addroundrect(0.318,0.400,trky,trky+trkh,fill=scales::alpha(NAVY,0.16),colour=NAVY,lw=0.9,r_mm=0.3)  # +/-700 kb window (flush with bar, no overhang)
addseg(0.359,trky,0.359,trky+trkh,colour=NAVY,lw=0.7)                               # predicted (center) bin
addtext(0.359, trky-0.010, "±700 kb window", T_TINY, colour=INK, hjust=0.5, vjust=1)
# (5) checkpoint badge
addroundrect(0.040,0.580,0.024,0.050,fill=BADGE,colour=FRAME,lw=0.6,r_mm=1.2)
addtext(0.055, 0.037, "60 frozen checkpoints  =  4 cell lines × 5 folds × 3 seeds {42, 13, 99}", T_SMALL, colour=INK, hjust=0, vjust=0.5, face="bold")

# =============================================================================
# PANEL D  — analysis roadmap (thumbnails clarified; matrix labels spaced)
# =============================================================================
ptag(0.640, 0.424, "D", "Analysis roadmap")
frame(0.640, 0.980, 0.020, 0.410)
stages<-c("Within-cell prediction","Benchmarking","Interpretability","Boundary localisation","Cross-cell transfer")
subs<-c("predicted vs measured","EpiInsula vs 7 methods","leave one track out","reconstruction at two loci","zero-shot source → target")
sy<-0.388; sh<-0.076; sx0<-0.662; sx1<-0.966
for(i in 1:5){ yt<-sy-(i-1)*sh; col<-STAGE[i]
  rr<-0.010; th<-seq(0,2*pi,length.out=40)
  addpoly(sx0*W+rr*W*cos(th), (yt-0.006)*H+rr*W*sin(th), fill="white", colour=col, lw=0.65)
  addtext(sx0, yt-0.006, as.character(i), T_SMALL, colour=col, hjust=0.5, vjust=0.5, face="bold")
  addtext(sx0+0.022, yt-0.006, stages[i], T_BODY, colour=INK, hjust=0, vjust=0.5, face="bold")
  addtext(sx0+0.022, yt-0.022, subs[i], T_TINY, colour=GREY, hjust=0, vjust=0.5)
  tx0<-sx0+0.022; tx1<-sx1-0.004; ty0<-yt-0.060; ty1<-yt-0.032
  if(i==1){ set.seed(3); xs<-sort(runif(44)); ys<-xs+rnorm(44,0,0.14)
    addseg(tx0,ty0+0.002,tx1,ty1,colour="#2B2B2B",lw=0.5,lty="22")
    for(k in seq_along(xs)) addpt((tx0+xs[k]*(tx1-tx0))*W,(ty0+pmin(pmax(ys[k],0),1)*(ty1-ty0))*H,shape=16,fill="#3B82B6",colour="#3B82B6",size=PT(2.0)) }
  else if(i==2){ hv<-c(1,.62,.58,.5,.46,.4,.36,.3,.26); nbar<-length(hv); step<-(tx1-tx0)/nbar; bw2<-step*0.72
    for(k in 1:nbar){ xb2<-tx0+(k-1)*step; addrect(xb2,xb2+bw2,ty0,ty0+hv[k]*(ty1-ty0),fill=if(k==1) STAGE[2] else "#CCD3DB",colour=NA) }
    addseg(tx0,ty0,tx1,ty0,colour=INK70,lw=0.5) }
  else if(i==3){ hv<-c(.95,.82,.62,.42,.30); cols<-unname(TRKCOL[c(1,2,3,4,6)]); nbar<-length(hv); bh<-(ty1-ty0)/nbar
    for(k in 1:nbar){ yb2<-ty1-k*bh+0.002; ln<-hv[k]*(tx1-tx0-0.02)
      addrect(tx0+0.02,tx0+0.02+ln,yb2,yb2+bh*0.62,fill=cols[k],colour=NA)
      addseg(tx0+0.02+ln,yb2+bh*0.31,tx0+0.02+ln+0.012,yb2+bh*0.31,colour="#2B2B2B",lw=0.4) }
    addseg(tx0+0.02,ty0,tx0+0.02,ty1,colour=INK70,lw=0.4) }
  else if(i==4){ xm<-seq(0,1,length.out=140); cx<-(tx0+tx1)/2
    c1<-exp(-0.5*((xm-0.5)/0.055)^2); c2<-0.55*exp(-0.5*((xm-0.5)/0.11)^2)+0.16*exp(-0.5*((xm-0.22)/0.05)^2)
    addseg(cx,ty0,cx,ty1,colour=ROSE,lw=0.5,lty="22")
    addpath((tx0+xm*(tx1-tx0))*W, (ty0+c2*(ty1-ty0))*H, colour="#4E6E96", lw=0.7)
    addpath((tx0+xm*(tx1-tx0))*W, (ty0+c1*(ty1-ty0))*H, colour=ROSE, lw=0.7)
    addseg(tx0,ty0,tx1,ty0,colour=INK70,lw=0.4) }
  else if(i==5){ cl<-c("H1","GM","IMR","K562"); nrC<-4; mh<-(ty1-ty0)/nrC; lab_x<-tx0+0.052; mx0<-lab_x+0.004; mw<-(tx1-mx0)/4
    vals<-matrix(c(.9,.4,.35,.3, .4,.9,.4,.3, .35,.4,.9,.35, .3,.3,.35,.9),4,4,byrow=TRUE)
    rp<-colorRampPalette(c("#F7E0DC","#D1495B","#7A1E12"))(100)
    for(r in 1:4){ addtext(lab_x, ty1-(r-0.5)*mh, cl[r], T_TINY, colour=INK70, hjust=1, vjust=0.5)
      for(c in 1:4) addrect(mx0+(c-1)*mw, mx0+c*mw, ty1-r*mh+0.001, ty1-(r-1)*mh-0.001, fill=rp[round(vals[r,c]*99)+1], colour="white", lw=0.3) } }
  if(i<5) addseg(sx0, yt-sh+0.018, sx0, yt-sh+0.006, colour=FRAME, lw=0.6)
}

# =============================================================================
# assemble
# =============================================================================
RECTS<-do.call(rbind,RECTS); TXTS<-do.call(rbind,TXTS); POLYS<-do.call(rbind,POLYS); PATHS<-do.call(rbind,PATHS); PTS<-do.call(rbind,PTS)
SEGA<-if(length(SEGA)) do.call(rbind,SEGA) else NULL; SEGL<-if(length(SEGL)) do.call(rbind,SEGL) else NULL
p<-ggplot()+
  geom_polygon(data=POLYS,aes(x,y,group=grp,fill=fill,colour=colour,linewidth=lw))+
  { if(!is.null(SEGL)) geom_segment(data=SEGL,aes(x,y,xend=xend,yend=yend,colour=colour,linewidth=lw,linetype=lty)) }+
  geom_rect(data=RECTS,aes(xmin=xmin,xmax=xmax,ymin=ymin,ymax=ymax,fill=fill,colour=colour,linewidth=lw,linetype=lty))+
  geom_path(data=PATHS,aes(x,y,group=grp,colour=colour,linewidth=lw,linetype=lty),lineend="round")+
  { if(!is.null(SEGA)) geom_segment(data=SEGA,aes(x,y,xend=xend,yend=yend,colour=colour,linewidth=lw),arrow=arrow(length=unit(1.3,"mm"),type="closed")) }+
  geom_point(data=PTS,aes(x,y,shape=shape,fill=fill,colour=colour,size=size),stroke=0.25)+
  geom_text(data=TXTS,aes(x,y,label=label,colour=colour,size=size),hjust=TXTS$hjust,vjust=TXTS$vjust,angle=TXTS$angle,fontface=TXTS$face,lineheight=TXTS$lh,family=FAM)+
  scale_fill_identity()+scale_colour_identity()+scale_size_identity()+scale_linewidth_identity()+scale_linetype_identity()+scale_shape_identity()+
  coord_fixed(1,xlim=c(0,W),ylim=c(0,H),expand=FALSE,clip="off")+theme_void()+theme(plot.margin=margin(1,1,1,1),legend.position="none")
save_fig(p,"Fig1",width_mm=W,height_mm=H)
cat("Fig1 portrait v2 (enriched B, filled C) done\n")
