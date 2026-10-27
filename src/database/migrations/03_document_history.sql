CREATE OR REPLACE FUNCTION set_updated_at() RETURNS trigger AS $$
BEGIN
    NEW.updated_at = now();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- documents: columns history, uploaded_at, updated_at, deleted_at
ALTER TABLE documents RENAME COLUMN created_at TO uploaded_at;
ALTER TABLE documents ADD COLUMN updated_at TIMESTAMPTZ NOT NULL DEFAULT now();
ALTER TABLE documents ADD COLUMN deleted_at TIMESTAMPTZ;
ALTER TABLE documents ADD CONSTRAINT ck_documents_hash_len CHECK (length(content_hash) = 64);

-- uniqueness only among available documents
ALTER TABLE documents DROP CONSTRAINT IF EXISTS documents_content_hash_key;
CREATE UNIQUE INDEX uq_documents_active_hash ON documents (content_hash) WHERE deleted_at IS NULL;
CREATE INDEX idx_documents_active_uploaded ON documents (uploaded_at DESC) WHERE deleted_at IS NULL;

CREATE TRIGGER trg_documents_updated_at
    BEFORE UPDATE ON documents
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- chunks
ALTER TABLE document_chunks ADD COLUMN start_char INTEGER, ADD COLUMN end_char INTEGER;
UPDATE document_chunks
SET start_char = COALESCE((metadata->>'start_char')::int, 0),
    end_char   = COALESCE((metadata->>'end_char')::int, 0);
ALTER TABLE document_chunks
    ALTER COLUMN start_char SET NOT NULL,
    ALTER COLUMN end_char SET NOT NULL;
ALTER TABLE document_chunks
    ADD CONSTRAINT ck_chunks_char_range CHECK (start_char >= 0 AND end_char >= start_char);
UPDATE document_chunks
SET metadata = metadata - 'start_char' - 'end_char' - 'filename' - 'file_type';

-- read chunks
CREATE VIEW active_chunks AS
SELECT c.id, c.document_id, c.chunk_index, c.content, c.start_char, c.end_char,
       c.metadata, d.filename, d.file_type
FROM document_chunks c
JOIN documents d ON d.id = c.document_id
WHERE d.deleted_at IS NULL;

-- history
CREATE TABLE audit_log (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    entity_type TEXT        NOT NULL,
    entity_id   UUID        NOT NULL,
    action      TEXT        NOT NULL
                CHECK (action IN ('create', 'update', 'soft_delete', 'restore', 'hard_delete')),
    old_data    JSONB,
    new_data    JSONB,
    changed_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX idx_audit_entity ON audit_log (entity_type, entity_id, changed_at DESC);

CREATE OR REPLACE FUNCTION audit_documents() RETURNS trigger AS $$
BEGIN
    IF TG_OP = 'INSERT' THEN
        INSERT INTO audit_log (entity_type, entity_id, action, new_data)
        VALUES ('document', NEW.id, 'create', to_jsonb(NEW) - 'text');
        RETURN NEW;
    ELSIF TG_OP = 'UPDATE' THEN
        INSERT INTO audit_log (entity_type, entity_id, action, old_data, new_data)
        VALUES (
            'document', NEW.id,
            CASE
                WHEN OLD.deleted_at IS NULL AND NEW.deleted_at IS NOT NULL THEN 'soft_delete'
                WHEN OLD.deleted_at IS NOT NULL AND NEW.deleted_at IS NULL THEN 'restore'
                ELSE 'update'
            END,
            to_jsonb(OLD) - 'text', to_jsonb(NEW) - 'text'
        );
        RETURN NEW;
    ELSE
        INSERT INTO audit_log (entity_type, entity_id, action, old_data)
        VALUES ('document', OLD.id, 'hard_delete', to_jsonb(OLD) - 'text');
        RETURN OLD;
    END IF;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_documents_audit
    AFTER INSERT OR UPDATE OR DELETE ON documents
    FOR EACH ROW EXECUTE FUNCTION audit_documents();
