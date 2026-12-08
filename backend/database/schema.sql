-- Azure SQL schema for the AI-Powered Investor Intelligence Platform.
-- Apply idempotently; guarded so re-runs do not fail.
-- Driver: pyodbc (ODBC Driver 18 for SQL Server).

IF OBJECT_ID('companies', 'U') IS NULL
CREATE TABLE companies (
    company_id   INT IDENTITY(1,1) NOT NULL,
    ticker       VARCHAR(10)       NOT NULL UNIQUE,
    name         NVARCHAR(256)     NOT NULL,
    sector       NVARCHAR(128)     NULL,
    updated_at   DATETIME2         NOT NULL DEFAULT SYSUTCDATETIME(),
    CONSTRAINT pk_companies PRIMARY KEY (company_id)
);

IF OBJECT_ID('documents', 'U') IS NULL
CREATE TABLE documents (
    document_id  INT IDENTITY(1,1) NOT NULL,
    company_id   INT               NOT NULL,
    ticker       VARCHAR(10)       NOT NULL,
    filing_type  VARCHAR(16)       NOT NULL DEFAULT '10-K',
    period_end   DATE              NULL,
    source_path  NVARCHAR(512)     NULL,
    ingested_at  DATETIME2         NOT NULL DEFAULT SYSUTCDATETIME(),
    CONSTRAINT pk_documents PRIMARY KEY (document_id),
    CONSTRAINT fk_documents_company FOREIGN KEY (company_id) REFERENCES companies (company_id),
    CONSTRAINT uq_documents UNIQUE (company_id, filing_type, period_end)
);

IF OBJECT_ID('kpis', 'U') IS NULL
CREATE TABLE kpis (
    kpi_id         INT IDENTITY(1,1) NOT NULL,
    document_id    INT               NULL,
    company_id     INT               NULL,
    ticker         VARCHAR(10)       NOT NULL,
    fiscal_year    INT               NOT NULL,
    metric_name    VARCHAR(64)       NOT NULL,
    value          FLOAT             NULL,
    unit           VARCHAR(32)       NULL,
    period         VARCHAR(32)       NULL,
    source_page    INT               NULL,
    confidence     FLOAT             NULL,
    currency       VARCHAR(8)        NOT NULL DEFAULT 'USD',
    derived        BIT               NOT NULL DEFAULT 0,
    value_display  NVARCHAR(64)      NULL,
    scale          VARCHAR(32)       NULL,
    citations_json NVARCHAR(MAX)     NULL,
    updated_at     DATETIME2         NOT NULL DEFAULT SYSUTCDATETIME(),
    CONSTRAINT pk_kpis PRIMARY KEY (kpi_id),
    CONSTRAINT fk_kpis_document FOREIGN KEY (document_id) REFERENCES documents (document_id),
    CONSTRAINT fk_kpis_company FOREIGN KEY (company_id) REFERENCES companies (company_id),
    CONSTRAINT uq_kpis UNIQUE (ticker, fiscal_year, metric_name)
);

CREATE INDEX ix_kpis_company_metric ON kpis (company_id, metric_name);
CREATE INDEX ix_documents_company ON documents (company_id);
