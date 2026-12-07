// AreTomo3's CTF and tilt values for tests/io/test_aretomo3_convention.py,
// linked against AreTomo3's own objects by build_and_run.sh.

#include "DataUtil/CDataUtilInc.h"
#include "AreTomo/FindCtf/CFindCtfInc.h"

#include <cstdio>
#include <cmath>
#include <vector>

namespace MDU = McAreTomo::DataUtil;
namespace MFC = McAreTomo::AreTomo::FindCtf;

static const double PI = 3.14159265358979323846;

static void jnum(float f)
{
	if(std::isnan(f))      printf("\"nan\"");
	else if(std::isinf(f)) printf(f > 0 ? "\"inf\"" : "\"-inf\"");
	else                   printf("%.17g", (double)f);
}

static void jkv(const char* k, float v) { printf("\"%s\": ", k); jnum(v); }

int main(void)
{
	printf("{\n");

	//-------------------------------------------------------------
	// 1. CCtfParam
	//-------------------------------------------------------------
	printf("\"ctf_param\": {\n");

	int    aKv[]   = {80, 120, 200, 300};
	float  aCs[]   = {0.0f, 2.0f, 2.7f};
	float  aAc[]   = {0.07f, 0.1f};
	float  aPix[]  = {0.5f, 1.0f, 1.35f, 2.0f};

	printf("  \"setup\": [\n");
	bool bFirst = true;
	for(int i = 0; i < 4; i++)
	for(int j = 0; j < 3; j++)
	for(int k = 0; k < 2; k++)
	for(int m = 0; m < 4; m++)
	{	MDU::CCtfParam p;
		p.Setup(aKv[i], aCs[j], aAc[k], aPix[m]);
		if(!bFirst) printf(",\n");
		bFirst = false;
		printf("    {\"kv\": %d, \"cs_mm\": %.17g, \"amp_contrast\": %.17g, "
		   "\"pixel_size\": %.17g, ",
		   aKv[i], (double)aCs[j], (double)aAc[k], (double)aPix[m]);
		jkv("m_fWavelength", p.m_fWavelength);            printf(", ");
		jkv("m_fCs", p.m_fCs);                            printf(", ");
		jkv("m_fAmpContrast", p.m_fAmpContrast);          printf(", ");
		jkv("m_fAmpPhaseShift", p.m_fAmpPhaseShift);      printf(", ");
		jkv("m_fPixelSize", p.m_fPixelSize);              printf(", ");
		jkv("wavelength_angstrom", p.GetWavelength(true));  printf(", ");
		jkv("wavelength_pixel", p.GetWavelength(false));
		printf("}");
	}
	printf("\n  ],\n");

	//-- defocus accessors ----------------------------------------
	// m_fDefocusMin / m_fDefocusMax are public and stored in pixels.
	float aDfPairs[][2] = {
		{     0.0f,      0.0f},
		{ 10000.0f,  10000.0f},
		{ 10000.0f,  12000.0f},
		{ 12000.0f,  10000.0f},   // min above max, to see what AreTomo3 does with it
		{ 20000.0f,  20500.0f},
		{ 35000.0f,  41000.0f},
		{ -5000.0f,   5000.0f},
		{  8000.0f,  50000.0f}
	};
	int iNumDf = (int)(sizeof(aDfPairs) / sizeof(aDfPairs[0]));

	printf("  \"defocus\": [\n");
	bFirst = true;
	for(int m = 0; m < 4; m++)
	for(int d = 0; d < iNumDf; d++)
	{	MDU::CCtfParam p;
		p.Setup(300, 2.7f, 0.07f, aPix[m]);
		p.m_fDefocusMin = aDfPairs[d][0];
		p.m_fDefocusMax = aDfPairs[d][1];
		if(!bFirst) printf(",\n");
		bFirst = false;
		printf("    {\"pixel_size\": %.17g, \"defocus_min_pixel\": %.17g, "
		   "\"defocus_max_pixel\": %.17g, ",
		   (double)aPix[m], (double)aDfPairs[d][0], (double)aDfPairs[d][1]);
		jkv("GetDefocusMin_pixel", p.GetDefocusMin(false));   printf(", ");
		jkv("GetDefocusMin_angstrom", p.GetDefocusMin(true)); printf(", ");
		jkv("GetDefocusMax_pixel", p.GetDefocusMax(false));   printf(", ");
		jkv("GetDefocusMax_angstrom", p.GetDefocusMax(true)); printf(", ");
		jkv("GetDfMean_pixel", p.GetDfMean(false));           printf(", ");
		jkv("GetDfMean_angstrom", p.GetDfMean(true));         printf(", ");
		jkv("GetDfSigma_pixel", p.GetDfSigma(false));         printf(", ");
		jkv("GetDfSigma_angstrom", p.GetDfSigma(true));
		printf("}");
	}
	printf("\n  ]\n},\n");

	//-------------------------------------------------------------
	// 2. CTiltInducedZ
	//-------------------------------------------------------------
	float aTilt[]     = {-60.0f, -40.0f, -15.0f, 0.0f, 15.0f, 40.0f, 60.0f};
	float aTiltAxis[] = {0.0f, 37.0f, 85.0f, 180.0f, 273.0f};
	float aTilt0[]    = {0.0f, 2.5f};
	float aBeta0[]    = {0.0f, -3.0f};
	float aOff[][2]   = {{0,0},{100,0},{0,100},{-80,60},{150,-40}};

	const float fCentDF  = 20000.0f;
	const float fPixSize = 1.0f;

	printf("\"tilt_induced_z\": {\n");
	printf("  \"cent_df\": %.17g,\n", (double)fCentDF);
	printf("  \"pix_size\": %.17g,\n", (double)fPixSize);
	printf("  \"entries\": [\n");
	bFirst = true;
	for(int a = 0; a < 7; a++)
	for(int b = 0; b < 5; b++)
	for(int c = 0; c < 2; c++)
	for(int d = 0; d < 2; d++)
	{	MFC::CTiltInducedZ tiz;
		tiz.Setup(aTilt[a], aTiltAxis[b], aTilt0[c], aBeta0[d]);
		for(int e = 0; e < 5; e++)
		{	float fCentZ = tiz.DoIt(aOff[e][0], aOff[e][1]);
			float fTileDFp = fCentDF + fCentZ * fPixSize * 1;
			float fTileDFm = fCentDF + fCentZ * fPixSize * (-1);
			if(!bFirst) printf(",\n");
			bFirst = false;
			printf("    {\"tilt\": %.17g, \"tilt_axis\": %.17g, "
			   "\"tilt0\": %.17g, \"beta0\": %.17g, "
			   "\"dx\": %.17g, \"dy\": %.17g, ",
			   (double)aTilt[a], (double)aTiltAxis[b],
			   (double)aTilt0[c], (double)aBeta0[d],
			   (double)aOff[e][0], (double)aOff[e][1]);
			jkv("delta_z", fCentZ);                    printf(", ");
			jkv("tile_df_handedness_plus", fTileDFp);  printf(", ");
			jkv("tile_df_handedness_minus", fTileDFm);
			printf("}");
		}
	}
	printf("\n  ]\n},\n");

	//-------------------------------------------------------------
	// 3. CCtfTheory, host-side evaluator
	//-------------------------------------------------------------
	struct CtfCase
	{	float fKv, fCs, fAc, fPix, fAstTol, fExtPhase;
		float fDfMin, fDfMax, fAzi;    // Angstrom, Angstrom, radian
	};
	CtfCase aCases[] = {
	  {300.0f, 2.7f,  0.07f, 1.0f,  -1.0f, 0.0f,       20000.0f, 20000.0f, 0.0f},
	  {300.0f, 2.7f,  0.07f, 1.0f,  -1.0f, 0.0f,       19000.0f, 21000.0f, 0.0f},
	  {300.0f, 2.7f,  0.07f, 1.0f,  -1.0f, 0.0f,       19000.0f, 21000.0f, (float)(PI/4)},
	  {300.0f, 2.7f,  0.07f, 1.0f,  -1.0f, 0.0f,       19000.0f, 21000.0f, (float)(PI/2)},
	  {300.0f, 2.7f,  0.07f, 1.0f,  -1.0f, (float)(PI/3), 15000.0f, 16500.0f, 0.7f},
	  {300.0f, 2.7f,  0.10f, 1.35f, -1.0f, 0.0f,       30000.0f, 32000.0f, 1.2f},
	  {300.0f, 0.0f,  0.07f, 1.0f,  -1.0f, 0.0f,       20000.0f, 20000.0f, 0.0f},
	  {200.0f, 2.0f,  0.07f, 1.0f,  -1.0f, 0.0f,       25000.0f, 27000.0f, -0.5f},
	  {200.0f, 2.7f,  0.10f, 0.85f, -1.0f, (float)(PI/6), 8000.0f, 9000.0f, 2.0f},
	  {120.0f, 2.7f,  0.07f, 2.0f,  -1.0f, 0.0f,       40000.0f, 45000.0f, 0.0f},
	  { 80.0f, 2.0f,  0.15f, 1.0f,  -1.0f, 0.0f,       12000.0f, 12000.0f, 0.0f},
	  {300.0f, 2.7f,  0.07f, 1.0f,  -1.0f, (float)(2.0*PI), 20000.0f, 24000.0f, 3.0f}
	};
	int iNumCases = (int)(sizeof(aCases) / sizeof(aCases[0]));

	float aFreq[] = {0.0f, 0.02f, 0.05f, 0.1f, 0.15f, 0.2f,
	                 0.25f, 0.3f, 0.4f, 0.5f};
	float aAzi[]  = {0.0f, (float)(PI/4), (float)(PI/2), (float)(3*PI/4)};
	float aDfAzi[] = {0.0f, (float)(PI/6), (float)(PI/4), (float)(PI/3),
	                  (float)(PI/2), (float)(2*PI/3), (float)PI};

	printf("\"ctf_theory\": {\n");
	printf("  \"source\": \"host-side CCtfTheory::Evaluate / CalcPhaseShift / "
	   "CalcDefocus / CalcNumExtrema / CalcNthZero, no GPU kernel used\",\n");
	printf("  \"cases\": [\n");
	for(int i = 0; i < iNumCases; i++)
	{	CtfCase& c = aCases[i];
		MFC::CCtfTheory ctf;
		ctf.Setup(c.fKv, c.fCs, c.fAc, c.fPix, c.fAstTol, c.fExtPhase);
		ctf.SetDefocus(c.fDfMin, c.fDfMax, c.fAzi);
		MDU::CCtfParam* pP = ctf.GetParam(false);
		if(i) printf(",\n");
		printf("    {\n");
		printf("      \"kv\": %.17g, \"cs_mm\": %.17g, \"amp_contrast\": %.17g,\n",
		   (double)c.fKv, (double)c.fCs, (double)c.fAc);
		printf("      \"pixel_size\": %.17g, \"ast_tol\": %.17g, "
		   "\"ext_phase_in\": %.17g,\n",
		   (double)c.fPix, (double)c.fAstTol, (double)c.fExtPhase);
		printf("      \"defocus_min_angstrom\": %.17g, "
		   "\"defocus_max_angstrom\": %.17g, \"ast_azimuth\": %.17g,\n",
		   (double)c.fDfMin, (double)c.fDfMax, (double)c.fAzi);
		printf("      ");
		jkv("m_fWavelength", pP->m_fWavelength);       printf(", ");
		jkv("m_fCs", pP->m_fCs);                       printf(", ");
		jkv("m_fAmpPhaseShift", pP->m_fAmpPhaseShift); printf(",\n      ");
		jkv("m_fExtPhase", pP->m_fExtPhase);           printf(", ");
		jkv("m_fDefocusMin_pixel", pP->m_fDefocusMin); printf(", ");
		jkv("m_fDefocusMax_pixel", pP->m_fDefocusMax); printf(",\n      ");
		jkv("GetExtPhase_rad", ctf.GetExtPhase(false));  printf(", ");
		jkv("GetExtPhase_deg", ctf.GetExtPhase(true));   printf(", ");
		jkv("GetPixelSize", ctf.GetPixelSize());       printf(",\n");

		printf("      \"calc_defocus\": [");
		for(int j = 0; j < 7; j++)
		{	if(j) printf(", ");
			printf("{\"azimuth\": %.17g, ", (double)aDfAzi[j]);
			jkv("defocus_pixel", ctf.CalcDefocus(aDfAzi[j]));
			printf("}");
		}
		printf("],\n");

		printf("      \"evaluate\": [");
		bool bF2 = true;
		for(int j = 0; j < 4; j++)
		for(int k = 0; k < 10; k++)
		{	if(!bF2) printf(", ");
			bF2 = false;
			printf("{\"freq\": %.17g, \"azimuth\": %.17g, ",
			   (double)aFreq[k], (double)aAzi[j]);
			jkv("phase_shift", ctf.CalcPhaseShift(aFreq[k], aAzi[j]));
			printf(", ");
			jkv("ctf", ctf.Evaluate(aFreq[k], aAzi[j]));
			printf(", \"num_extrema\": %d}",
			   ctf.CalcNumExtrema(aFreq[k], aAzi[j]));
		}
		printf("],\n");

		printf("      \"nth_zero\": [");
		bF2 = true;
		for(int j = 0; j < 4; j++)
		for(int n = 1; n <= 8; n++)
		{	if(!bF2) printf(", ");
			bF2 = false;
			printf("{\"n\": %d, \"azimuth\": %.17g, ", n, (double)aAzi[j]);
			jkv("freq", ctf.CalcNthZero(n, aAzi[j]));
			printf("}");
		}
		printf("]\n    }");
	}
	printf("\n  ]\n}");

	printf(",\n\"provenance\": {}\n");
	printf("}\n");
	return 0;
}
